"""VFS Transition Compiler support for declarative transition rules."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Any, Protocol, cast

import torch

from townlet.config.interaction_type import INTERACTION_TYPES, PROGRESS_INTERACTION_TYPES
from townlet.vfs import vtc_kernels
from townlet.vfs.namespace import (
    ENGINE_AGENT_ID,
    ENGINE_TEMPORAL,
    TRANSITION_RULE,
    TRANSITION_WRITE,
    ExpansionDepthError,
    ExpressionSource,
    Namespace,
    ReadContext,
    SpellingError,
    Symbol,
    bind_reads,
    expression_sources,
    inline_expression_reads,
)
from townlet.vfs.profiles import CompiledGlobalProfile
from townlet.vfs.random_draws import DrawInstant
from townlet.vfs.schema import VariableDef, VariableScope, WriteSpec
from townlet.vfs.storage_dtype import (
    BATCH_ROW_REFERENCE_TYPES,
    ELEMENT_PAYLOAD_TYPES,
    NON_NUMERIC_TYPES,
    admitted_write_result_types,
    to_storage_dtype,
)
from townlet.vfs.transition_graph import INTERACTION_PHASE, TransitionPhaseGraph
from townlet.world.expression import ASTNode, FunctionCall, IfThenElse, PathAccess, Variable, read_paths
from townlet.world.expression.ast_nodes import BinaryOp, Constant, OperatorType, UnaryOp
from townlet.world.expression.checked import Expr, Origin, check_expr
from townlet.world.expression.context import ExecutionContext, InteractionSlots
from townlet.world.expression.domain import require_finite_written
from townlet.world.expression.evaluator import Evaluator
from townlet.world.expression.frame import Frame
from townlet.world.expression.functions import (
    EVERY_REQUIREMENT,
    FUNCTION_SPECS,
    REQUIRES_ACTIONS,
    REQUIRES_INTERACTIONS,
    REQUIRES_RANDOM,
    unserved_requirement,
)
from townlet.world.expression.type_checker import TypeCheckError


class VTCActionWriteSource(Protocol):
    """Minimal action shape needed by the VTC action-write compiler."""

    @property
    def id(self) -> int: ...

    @property
    def name(self) -> str: ...

    @property
    def source_affordance(self) -> str | None: ...

    @property
    def writes(self) -> Sequence[WriteSpec | Mapping[str, Any]]: ...


class VTCThresholdCascadeSource(Protocol):
    """Minimal cascade shape needed by the VTC threshold-cascade compiler."""

    @property
    def source(self) -> str: ...

    @property
    def target(self) -> str: ...

    @property
    def threshold(self) -> float: ...

    @property
    def strength(self) -> float: ...


class VTCPassiveDepletionSource(Protocol):
    """Minimal meter shape needed by the VTC passive-depletion compiler."""

    @property
    def name(self) -> str: ...

    @property
    def depletion(self) -> Any: ...

    @property
    def recovery(self) -> Any: ...

    @property
    def bounds(self) -> Any: ...


class VTCModulationSource(Protocol):
    """Minimal modulation shape needed by the VTC modulation compiler."""

    @property
    def bar(self) -> str: ...

    @property
    def affordances(self) -> Sequence[str]: ...

    @property
    def type(self) -> str: ...

    @property
    def threshold(self) -> float: ...

    @property
    def min_multiplier(self) -> float: ...


class VTCAffordanceGateSource(Protocol):
    """Minimal affordance shape needed by the VTC operating-hour gate compiler."""

    @property
    def name(self) -> str: ...

    @property
    def opening_hours(self) -> Any: ...


class VTCInteractionProgressSource(Protocol):
    """Minimal affordance shape needed by the VTC interaction-progress compiler."""

    @property
    def name(self) -> str: ...

    @property
    def interaction_type(self) -> str: ...

    @property
    def duration_ticks(self) -> int | None: ...


class VTCTransitionRuleSource(Protocol):
    """Minimal rule shape needed by the VTC transition-rule compiler."""

    @property
    def id(self) -> str: ...

    @property
    def phase(self) -> str: ...

    @property
    def condition(self) -> str | None: ...

    @property
    def writes(self) -> Sequence[Mapping[str, Any] | WriteSpec]: ...


@dataclass(frozen=True)
class CompiledVTCActionWrite:
    """A parsed VTC action write with the metadata needed for masked execution."""

    action_id: int
    action_name: str
    source_affordance: str | None
    affordance_index: int | None
    variable_id: str
    target_scope: VariableScope
    expression: str = field(metadata={"identity": False})
    expression_ast: ASTNode = field(metadata={"identity": False})
    condition: str | None = field(metadata={"identity": False})
    condition_ast: ASTNode | None = field(metadata={"identity": False})
    composition: str
    phase: str
    priority: int
    clamp: tuple[float, float] | None
    telemetry_label: str = field(metadata={"identity": False})
    authored_expression: Expr
    authored_condition_ast: ASTNode | None
    draw_site: str | None
    """``action:<name>:<write index>`` when the expression or condition draws (``random_draws``); else None."""


@dataclass(frozen=True)
class CompiledVTCThresholdCascade:
    """A parsed VTC threshold-delta relationship rule."""

    rule_id: str
    kind: str
    source_variable_id: str
    variable_id: str
    expression: str = field(metadata={"identity": False})
    expression_ast: ASTNode
    condition: str = field(metadata={"identity": False})
    condition_ast: ASTNode
    composition: str
    phase: str
    priority: int
    clamp: tuple[float, float] | None
    telemetry_label: str = field(metadata={"identity": False})
    cascade_threshold: float
    cascade_strength: float


@dataclass(frozen=True)
class CompiledVTCPassiveDepletion:
    """A parsed VTC passive-depletion rule."""

    rule_id: str
    kind: str
    source_variable_id: str
    variable_id: str
    expression: str = field(metadata={"identity": False})
    expression_ast: ASTNode
    condition: str | None = field(metadata={"identity": False})
    condition_ast: ASTNode | None
    composition: str
    phase: str
    priority: int
    clamp: tuple[float, float] | None
    telemetry_label: str = field(metadata={"identity": False})
    passive_rate: float
    recovery_rate: float


@dataclass(frozen=True)
class CompiledVTCBoundsClamp:
    """A compiled bounds-invariant rule for the `clamp_and_validate` phase.

    One rule per declared meter, sourced from `bars.*.bounds`. This is the
    end-of-transition invariant, not a replacement for VTC rule clamps or the
    environment's per-write ceilings. Mid-tick clamps affect later operations
    in the same tick, including passive depletion.
    """

    rule_id: str
    kind: str
    source_variable_id: str
    variable_id: str
    expression: str = field(metadata={"identity": False})
    expression_ast: ASTNode
    condition: str | None = field(metadata={"identity": False})
    condition_ast: ASTNode | None
    composition: str
    phase: str
    priority: int
    clamp: tuple[float, float] | None
    telemetry_label: str = field(metadata={"identity": False})


@dataclass(frozen=True)
class CompiledVTCModulation:
    """A parsed VTC affordance modulation rule."""

    rule_id: str
    kind: str
    source_variable_id: str
    target_affordance_id: str
    variable_id: str
    expression: str = field(metadata={"identity": False})
    expression_ast: ASTNode
    condition: str | None = field(metadata={"identity": False})
    condition_ast: ASTNode | None
    composition: str
    phase: str
    priority: int
    clamp: tuple[float, float] | None
    telemetry_label: str = field(metadata={"identity": False})
    modulation_threshold: float
    min_multiplier: float


@dataclass(frozen=True)
class CompiledVTCAffordanceGate:
    """A parsed VTC operating-hour gate for one affordance."""

    rule_id: str
    kind: str
    source_variable_id: str
    target_affordance_id: str
    variable_id: str
    expression: str = field(metadata={"identity": False})
    expression_ast: ASTNode
    condition: str | None = field(metadata={"identity": False})
    condition_ast: ASTNode | None
    composition: str
    phase: str
    priority: int
    clamp: tuple[float, float] | None
    telemetry_label: str = field(metadata={"identity": False})


@dataclass(frozen=True)
class CompiledVTCInteractionProgress:
    """A parsed VTC progress-advance rule for one multi-tick affordance."""

    rule_id: str
    kind: str
    source_variable_id: str
    target_affordance_id: str
    variable_id: str
    expression: str = field(metadata={"identity": False})
    expression_ast: ASTNode
    condition: str | None = field(metadata={"identity": False})
    condition_ast: ASTNode | None
    composition: str
    phase: str
    priority: int
    clamp: tuple[float, float] | None
    telemetry_label: str = field(metadata={"identity": False})
    duration_ticks: int


@dataclass(frozen=True)
class CompiledVTCInteractionCompletionBonus:
    """A parsed VTC completion event rule for one multi-tick affordance."""

    rule_id: str
    kind: str
    source_variable_id: str
    target_affordance_id: str
    variable_id: str
    expression: str = field(metadata={"identity": False})
    expression_ast: ASTNode
    condition: str | None = field(metadata={"identity": False})
    condition_ast: ASTNode | None
    composition: str
    phase: str
    priority: int
    clamp: tuple[float, float] | None
    telemetry_label: str = field(metadata={"identity": False})
    duration_ticks: int


@dataclass(frozen=True)
class CompiledVTCTransitionRule:
    """A parsed VTC transition rule: one condition-gated write to a VFS variable."""

    rule_id: str
    effect: str | None = field(metadata={"identity": False})
    variable_id: str
    expression: str = field(metadata={"identity": False})
    expression_ast: ASTNode = field(metadata={"identity": False})
    condition: str | None = field(metadata={"identity": False})
    condition_ast: ASTNode | None = field(metadata={"identity": False})
    composition: str
    phase: str
    priority: int
    clamp: tuple[float, float] | None
    telemetry_label: str = field(metadata={"identity": False})
    target_scope: VariableScope
    authored_expression: Expr
    authored_condition_ast: ASTNode | None
    draw_site: str | None
    """``rule:<id>:<write index>`` when the expression or condition draws (``random_draws``); else None."""
    rule_condition_draws: int
    """How many draws the rule-level condition makes; they lead the combined condition and are
    keyed on the rule (``rule:<id>:condition``), so every write of the rule sees the same ones."""
    reads: tuple[str, ...] = field(metadata={"identity": False})
    """The ids of the variables (and meter bars) the expression and condition read, sorted.

    Derived from the two ASTs at compile time, never authored (VFS round-2 S8): each read
    (``x`` for a variable, ``bar.x`` for a meter) resolves through the one resolver
    (``townlet.vfs.namespace``) to its storage name. The ASTs are already identity, so
    this is not hashed."""


@dataclass(frozen=True)
class _VTCActionWriteEffect:
    """Computed action-write candidate for one atomic VTC phase commit."""

    write: CompiledVTCActionWrite
    expression_value: torch.Tensor
    write_mask: torch.Tensor


@dataclass(frozen=True)
class _VTCTransitionRuleEffect:
    """Computed social-rule candidate for one atomic VTC phase commit."""

    rule: CompiledVTCTransitionRule
    expression_value: torch.Tensor
    write_mask: torch.Tensor


@dataclass(frozen=True)
class VTCInteractionProgressResult:
    """Result of one VTC interaction-progress transition step."""

    interaction_progress: torch.Tensor
    ticks_done: torch.Tensor
    completion_mask: torch.Tensor
    last_affordances: list[str | None]
    last_positions: torch.Tensor


@dataclass(frozen=True)
class VTCWriteResult:
    """A snapshot plus selected write targets, before composition or equality.

    ``attempted_targets`` names every target whose write fired in any world.
    ``written_meter_rows`` holds, per meter written, the worlds whose write fired: the rows
    the phase commit holds to the meter's bounds (S1: a world that did not write is never
    clamped by another world's write).
    """

    values: dict[str, torch.Tensor]
    attempted_targets: frozenset[str]
    written_meter_rows: dict[str, torch.Tensor]


def _record_written_meter_rows(
    written: dict[str, torch.Tensor], variable_id: str, write_mask: torch.Tensor, bar_names: AbstractSet[str]
) -> None:
    """OR one effect's fired rows into its meter's written rows (a meter is one row per world)."""
    if variable_id not in bar_names:
        return
    rows = write_mask.to(dtype=torch.bool)
    if variable_id in written:
        rows = rows | written[variable_id]
    written[variable_id] = rows


@dataclass(frozen=True)
class VTCWriteRefusal:
    """One authored transition write the compiled schedule cannot apply.

    ``kind`` is ``phase`` (scheduled where it cannot run), ``scope`` (its target has
    no row the write can address) or ``type`` (its expression or condition does not
    type-check against the declared target), or ``depth`` (substitution exceeds
    the AST depth limit). The universe compiler maps it to an error code.
    """

    origin_key: str
    kind: str
    message: str
    origin: Origin | None = None


@dataclass(frozen=True)
class VTCWriteTarget:
    """Declared identity of one state an authored write may name.

    ``type`` is the declared VFS type (``scalar``, ``bool``, ``agent_ref``, ...); a
    meter bar is agent-scoped ``scalar`` storage with ``meter=True``, spelled
    ``bar.<name>`` by every write and read (``townlet.vfs.namespace``).
    """

    scope: VariableScope
    type: str
    shape: tuple[int, ...]
    meter: bool
    expression: ExpressionSource | None
    """The variable's compiled expression as a write reads it; None for storage (VFS round-2 S4)."""


def vtc_write_targets(
    vfs_variables: Iterable[VariableDef],
    meter_names: Iterable[str],
    expression_profiles: Sequence[CompiledGlobalProfile | None],
) -> dict[str, VTCWriteTarget]:
    """Every state a VTC write expression may read or write, by bare name, with its expression if it has one."""
    expressions = expression_sources(expression_profiles)
    targets = {
        variable.id: VTCWriteTarget(
            VariableScope(variable.scope),
            variable.type,
            tuple(variable.shape or ()),
            meter=False,
            expression=expressions.pop(variable.id, None),
        )
        for variable in vfs_variables
    }
    if expressions:
        raise ValueError(f"Compiled expression variable(s) {sorted(expressions)} have no runtime VFS variable")
    targets.update({name: VTCWriteTarget(VariableScope.AGENT, "scalar", (), meter=True, expression=None) for name in meter_names})
    return targets


def _write_namespace(targets: Mapping[str, VTCWriteTarget]) -> Namespace:
    """The one resolver (VFS round-2 S5) over every state a transition write may read or write."""
    return Namespace(
        variables=[(name, target.scope, target.type, target.shape) for name, target in targets.items() if not target.meter],
        meters=[name for name, target in targets.items() if target.meter],
        item_profiles={},
    )


def _resolve_write_target(variable_id: str, namespace: Namespace, prefix: str) -> tuple[str, None] | tuple[None, str]:
    """The storage name a write's authored target spells, or why the spelling refuses.

    A write target is a reference like any read: a variable by its bare id, a meter as
    ``bar.<name>``. An engine name (``agent_id``) is no state.
    """
    try:
        symbol = namespace.resolve_write(variable_id, TRANSITION_WRITE)
    except SpellingError as exc:
        return None, f"{prefix}: the write target {exc}"
    return symbol.name, None


def _generated_float(value: float) -> ASTNode:
    """Build the original literal tree, including unary minus for signed zero."""
    value = float(value)
    if _format_rule_float(value).startswith("-"):
        return UnaryOp(OperatorType.SUB, Constant(-value))
    return Constant(value)


def _meter_read(name: str) -> PathAccess:
    return PathAccess(("bar", name))


def _check_write_expression(text: str, key: str, namespace: Namespace, checked: Mapping[str, Expr] | None, context: ReadContext) -> Expr:
    if checked is not None:
        return checked[key]
    return check_expr(text, Origin.synthetic("<VTC>", key), context, namespace)


def _inline_write_reads(
    sources: Mapping[str, ExpressionSource],
    *,
    expression: Expr,
    expression_text: str,
    predicates: Sequence[Expr],
    condition_text: str | None,
    origin_key: str,
    prefix: str,
) -> tuple[ASTNode, ASTNode | None] | VTCWriteRefusal:
    """A write's expression and condition with every expression variable they read inlined (VFS round-2 S4).

    Conditions on the rule and on the write combine under one AND node. Reserve
    that node's depth while lowering each operand at its own authored origin.
    """
    checks = [("expression", expression, expression_text, 0)]
    if predicates:
        assert condition_text is not None
        checks.extend(("condition", predicate, condition_text, int(len(predicates) == 2)) for predicate in predicates)
    inlined: list[ASTNode] = []
    for label, expr, text, enclosing_depth in checks:
        try:
            inlined.append(inline_expression_reads(expr.ast, sources, consumer="a transition write", enclosing_depth=enclosing_depth))
        except SpellingError as exc:
            kind = "type"
            if isinstance(exc, ExpansionDepthError):
                kind = "depth"
            return VTCWriteRefusal(origin_key, kind, f"{prefix} {label} '{text}' {exc}", expr.origin)
    match inlined:
        case [value, rule, write]:
            return value, BinaryOp(op=OperatorType.AND, left=rule, right=write)
        case [value, condition]:
            return value, condition
        case [value]:
            return value, None
        case _:
            raise AssertionError("A write has one value and at most two predicates")


def _expression_sources_of(targets: Mapping[str, VTCWriteTarget]) -> dict[str, ExpressionSource]:
    return {name: target.expression for name, target in targets.items() if target.expression is not None}


def _write_shape_refusal(
    *,
    expression_expr: Expr,
    expression: str,
    predicates: Sequence[Expr],
    condition: str | None,
    admitted_expression: frozenset[str],
    admitted_condition: frozenset[str],
    target_id: str,
    target_scope: VariableScope,
    prefix: str,
) -> str | None:
    """Why a write's expression or condition has a shape its target's scope cannot hold, or None.

    Runs after the type check: the type proves the payload, this proves the axes, so
    an affordance read into an agent row, or an agent value into a global target,
    refuses here instead of failing (or broadcasting by coincidence) at step.
    """
    checks = [("expression", expression_expr, expression, admitted_expression)]
    if predicates:
        assert condition is not None
        checks.extend(("condition", predicate, condition, admitted_condition) for predicate in predicates)
    for kind, expr, text, admitted in checks:
        shape = expr.rows
        if shape in admitted:
            continue
        return (
            f"{prefix} {kind} '{text}' is {shape}-shaped, but its target '{target_id}' has declared scope "
            f"'{target_scope.value}', which admits {' or '.join(sorted(admitted))}-shaped values."
        )
    return None


def _element_payload_refusal(
    *, expression_ast: ASTNode, expression: str, target_id: str, target_type: str, composition: str, prefix: str
) -> str | None:
    """Why a write's value cannot fill the elements of a vector/tensor target, or None.

    A write expression is a number (``admitted_write_result_types``), so on a target whose row
    carries elements it fills every element. A constant fills them the same way in every
    world, everywhere it runs. A per-row value (an agent variable, a meter, a global,
    ``agent_id``) would be spread over the elements implicitly; action writes and transition
    rules share one policy, explicit over implicit, and refuse it. An occupancy claim writes
    its claimant payload into a slot, not across elements, and is checked by its own program.
    ``expression_ast`` is the inlined AST: an expression variable that is itself constant
    is a constant.
    """
    if target_type not in ELEMENT_PAYLOAD_TYPES or composition in AFFORDANCE_OCCUPANCY_COMPOSITIONS:
        return None
    if _is_constant(expression_ast):
        return None
    reads = sorted(read_paths(expression_ast))
    if reads:
        what = f"it reads {', '.join(reads)}"
    elif expression_uses_draws(expression_ast):
        what = "it draws a random value per row"
    else:
        what = f"it calls {', '.join(f'{name}()' for name in _runtime_state_calls(expression_ast))}, which differs per row"
    return (
        f"{prefix} writes '{expression}' ({what}) into {target_type} '{target_id}'. A write "
        f"expression is one number per row, and a {target_type} row has elements, so the value would be spread over "
        "every element implicitly. A vector or tensor target takes a constant (it fills every element); to carry a "
        "per-row quantity, declare a scalar variable and write that."
    )


REFERENCE_WRITE_COMPOSITIONS = frozenset({"overwrite", "claim_if_free"})
"""How a write into an ``agent_ref``/``item_ref`` may compose: by replacing the row (an occupancy
claim replaces it with the claimant when free). Every other composition does arithmetic or
ordering on a row index."""


def _write_type_refusal(
    schema: Mapping[str, str],
    *,
    checked_expression: Expr,
    expression: str,
    condition_type: str | None,
    condition: str | None,
    target_id: str,
    target_type: str,
    composition: str,
    clamp: tuple[float, float] | None,
    prefix: str,
) -> str | None:
    """Why a write's expression or condition cannot type-check against its target, or None."""
    if target_type in BATCH_ROW_REFERENCE_TYPES and composition not in REFERENCE_WRITE_COMPOSITIONS:
        return (
            f"{prefix} composes '{composition}' into {target_type} '{target_id}'. A reference names a row; arithmetic "
            f"or ordering on it can name any row, so a reference write composes only as "
            f"{' or '.join(sorted(REFERENCE_WRITE_COMPOSITIONS))}."
        )
    # A capacity claim's clamp declares the slot count, not a bound on the value.
    if clamp is not None and target_type in NON_NUMERIC_TYPES and composition != "capacity_claim":
        if target_type == "bool":
            what = "a bool is a truth value, which no bounds apply to"
        else:
            what = f"an {target_type} is a row index, and bounding it would rewrite which row it names"
        return f"{prefix} clamps {target_type} '{target_id}' to {list(clamp)}. A clamp bounds a number; {what}. Write 'clamp: null'."
    expression_ast = checked_expression.ast
    result_type = checked_expression.type
    admitted = admitted_write_result_types(target_type)
    if result_type not in admitted:
        return (
            f"{prefix} assigns a {result_type} expression '{expression}' to '{target_id}', declared {target_type} "
            f"(admits {', '.join(sorted(admitted))}). Storage writes never coerce dtype; author an expression of the declared type."
        )
    if target_type in BATCH_ROW_REFERENCE_TYPES and _is_constant(expression_ast):
        constant = _constant_value(expression_ast)
        if constant != -1:
            return (
                f"{prefix} assigns the constant {constant} to {target_type} '{target_id}'. A constant is the same "
                "batch row in every world, and the batch is independent worlds (S1), so in every other world it names "
                "another world's entity. Write -1 (null), or a reference this world holds (agent_id for its agent)."
            )
    if target_type in BATCH_ROW_REFERENCE_TYPES and not _world_local_reference(expression_ast, target_type, schema):
        own = ""
        if target_type == "agent_ref":
            own = "agent_id (the acting agent), "
        return (
            f"{prefix} assigns '{expression}' to {target_type} '{target_id}', which is not provably an entity of the "
            "writing world. The batch is independent worlds (S1), so a reference holds a row of its own world or null; "
            f"a reference write is -1 (null), {own}a {target_type} read of this world's state, or where(...) / "
            "if-then-else choosing between those. Arithmetic on a reference is refused: it can name any row."
        )
    if condition_type is not None and condition_type != "bool":
        return f"{prefix} condition '{condition}' is {condition_type}, not bool."
    return None


def expression_uses_draws(ast: ASTNode) -> bool:
    """Whether ``ast`` calls a function that requires randomness (``uniform``, ``normal_dist``)."""
    return _draw_count(ast) > 0


def _draw_count(ast: ASTNode) -> int:
    """How many sampling calls ``ast`` makes, each a draw site of its owner."""
    return _calls_requiring(ast, REQUIRES_RANDOM)


def acted_action_names(ast: ASTNode) -> tuple[str, ...]:
    """The action names ``ast`` passes to ``acted()``, in call order."""
    names: list[str] = []

    def visit(value: Any) -> None:
        if isinstance(value, FunctionCall) and value.function_name == "acted":
            for arg in value.arguments:
                if isinstance(arg, Constant) and isinstance(arg.value, str):
                    names.append(arg.value)
        if isinstance(value, ASTNode):
            for ast_field in fields(value):
                visit(getattr(value, ast_field.name))
        elif isinstance(value, list | tuple):
            for item in value:
                visit(item)

    visit(ast)
    return tuple(names)


def refuse_unknown_acted_actions(program: VTCTransitionRuleProgram, action_names: Sequence[str], *, scope_key: str) -> None:
    """Refuse a rule whose ``acted()`` names no action of the level's action space."""
    refusals = [
        VTCWriteRefusal(
            origin_key=f"{scope_key}:{rule.rule_id}",
            kind="type",
            message=(
                f"Transition rule {rule.rule_id!r} calls acted({name!r}), but this level has no action {name!r}. "
                f"Name one of its actions: {', '.join(action_names)}."
            ),
        )
        for rule in program.rules
        for ast in (rule.expression_ast, rule.condition_ast)
        if ast is not None
        for name in acted_action_names(ast)
        if name not in action_names
    ]
    if refusals:
        raise VTCWriteRefusalError(tuple(dict.fromkeys(refusals)))


def _interaction_read_before_interactions_refusal(
    phase_graph: TransitionPhaseGraph, *, phase: str, asts: Sequence[ASTNode | None], prefix: str
) -> str | None:
    """Why a rule write reads this step's interactions at a phase before they resolve, or None.

    The engine resolves a step's interactions as ``INTERACTION_PHASE`` opens. At any earlier phase a
    function that declares it reads them (``interacted()``, ``completed()``) reads the cleared slots,
    false in every world, every step.
    """
    if INTERACTION_PHASE not in phase_graph.ordered_phases or phase_graph.sort_key(phase) >= phase_graph.sort_key(INTERACTION_PHASE):
        return None
    names = tuple(
        dict.fromkeys(
            name
            for ast in asts
            if ast is not None
            for name in _runtime_state_calls(ast)
            if REQUIRES_INTERACTIONS in FUNCTION_SPECS[name].requires
        )
    )
    if not names:
        return None
    calls = ", ".join(f"{name}()" for name in names)
    return (
        f"{prefix} calls {calls} at phase '{phase}', before this step's interactions resolve, so it would read "
        f"false in every world. Schedule it at '{INTERACTION_PHASE}' or later."
    )


def _calls_requiring(ast: ASTNode, requirement: str) -> int:
    """How many calls in ``ast`` are to a function that declares ``requirement``."""
    count = 0

    def visit(value: Any) -> None:
        nonlocal count
        if isinstance(value, FunctionCall):
            spec = FUNCTION_SPECS.get(value.function_name)
            if spec is not None and requirement in spec.requires:
                count += 1
        if isinstance(value, ASTNode):
            for ast_field in fields(value):
                visit(getattr(value, ast_field.name))
        elif isinstance(value, list | tuple):
            for item in value:
                visit(item)

    visit(ast)
    return count


def _draw_site(site: str, expression_ast: ASTNode, condition_ast: ASTNode | None) -> str | None:
    """``site`` when the write's expression or condition draws, else None (it needs no draws)."""
    if expression_uses_draws(expression_ast) or (condition_ast is not None and expression_uses_draws(condition_ast)):
        return site
    return None


def _runtime_state_calls(ast: ASTNode) -> tuple[str, ...]:
    """The functions ``ast`` calls that declare a requirement on their execution context, in call order."""
    names: list[str] = []

    def visit(value: Any) -> None:
        if isinstance(value, FunctionCall):
            spec = FUNCTION_SPECS.get(value.function_name)
            if spec is not None and spec.requires:
                names.append(value.function_name)
        if isinstance(value, ASTNode):
            for ast_field in fields(value):
                visit(getattr(value, ast_field.name))
        elif isinstance(value, list | tuple):
            for item in value:
                visit(item)

    visit(ast)
    return tuple(dict.fromkeys(names))


def _is_constant(ast: ASTNode) -> bool:
    """A constant reads no state and calls nothing that needs runtime state: the same value in
    every world, every tick.

    "Reads nothing" alone is not constancy: ``uniform()`` draws, and ``acted()``,
    ``interacted()`` and ``completed()`` read this step's actions and interactions, without
    naming a variable. A function's declared requirements decide it, never its name: any
    requirement on the execution context makes the expression per row, so it is never
    spread over a vector's elements nor folded at compile time.
    """
    return not read_paths(ast) and not _runtime_state_calls(ast)


def _constant_value(ast: ASTNode) -> int:
    """The integer a constant expression (``_is_constant``) evaluates to."""
    assert _is_constant(ast), "only a constant folds at compile time"
    frame = Frame(1, ())
    context = ExecutionContext(
        frame, {}, torch.device("cpu"), None, None, None, None, None, substrate=None, meter_bounds=None, interactions=None
    )
    return int(Evaluator(frame, context).settled_live(ast, site="constant fold", live=None)[0])


def _world_local_reference(ast: ASTNode, target_type: str, schema: Mapping[str, str]) -> bool:
    """Whether ``ast`` provably names an entity of the writing world, or null, for a ``target_type`` reference.

    A syntactic rule, since the type system cannot prove row membership: null (a
    read-free expression equal to -1), ``agent_id`` for an ``agent_ref`` (the acting
    agent's own row, its world under S1), a read of a ``target_type`` reference (the
    registry refuses any stored reference outside its row's world), or ``where`` /
    if-then-else whose two value branches are themselves such. Anything else, such as
    ``agent_id * 0``, can name another world's row and is refused.
    """
    if _is_constant(ast):
        return _constant_value(ast) == -1
    if not read_paths(ast):
        return False  # a draw reads nothing and is no world's entity
    if isinstance(ast, Variable | PathAccess):
        if isinstance(ast, Variable):
            path = ast.name
        else:
            path = ".".join(ast.segments)
        return (target_type == "agent_ref" and path == ENGINE_AGENT_ID) or schema.get(path) == target_type
    if isinstance(ast, IfThenElse):
        branches = [ast.true_branch, ast.false_branch]
    elif isinstance(ast, FunctionCall) and ast.function_name == "where" and len(ast.arguments) == 3:
        branches = list(ast.arguments[1:])
    else:
        return False
    return all(_world_local_reference(branch, target_type, schema) for branch in branches)


class VTCWriteRefusalError(ValueError):
    """Transition writes refused at compile: their phase or their target's scope cannot apply them.

    ``origin_key`` is the source-map key of the authored write, so the universe
    compiler can locate each refusal at ``file:line``.
    """

    def __init__(self, refusals: tuple[VTCWriteRefusal, ...]) -> None:
        self.refusals = refusals
        super().__init__("\n".join(refusal.message for refusal in refusals))


_RENAMED_PHASES: Mapping[str, str] = MappingProxyType(
    {
        "ingest_actions": "before_movement",
        "advance_global_time": "before_movement",
        "compute_action_legality_masks": "before_movement",
        "apply_movement_and_wait_costs": "after_movement",
        "apply_action_costs": "after_access",
        "apply_action_effects": "after_interactions",
        "apply_completion_bonuses": "after_completions",
        "apply_passive_depletion": "tick",
        "apply_threshold_cascades": "after_tick",
        "apply_transition_rules": "after_effects",
    }
)
"""Retired phase names, each with the one that replaced it: a refusal names the one to write.

Three named engine events that never happened there; they are one phase, ``before_movement``.
"""


def _unknown_phase_reason(phase: str) -> str:
    reason = f"unknown phase '{phase}', which is not a transition phase"
    if phase == "evaluate_terminal_conditions":
        return f"{reason}; schedule the write at 'clamp_and_validate' or earlier"
    if phase in _RENAMED_PHASES:
        return f"{reason}; write '{_RENAMED_PHASES[phase]}'"
    return reason


def _clamp_in_dtype(value: torch.Tensor, clamp: tuple[float, float] | None) -> torch.Tensor:
    """Clamp a storage-typed candidate without changing its dtype.

    ``torch.clamp`` promotes integer storage to float when the authored bounds are
    floats; a clamp bounds a value, it never retypes it.
    """
    if clamp is None:
        return value
    low, high = clamp
    return torch.clamp(value, min=low, max=high).to(dtype=value.dtype)


def _require_draws(expressions: Iterable[ASTNode], draws: DrawInstant | None, worlds: int, label: str) -> None:
    """A program whose expression samples runs with the instant's draws, never torch's global stream (S1).

    The compiler admits a draw in a write or rule because the transition phases carry the
    counter-based draws (``TRANSITION_WRITE``); a caller that runs them without them, or for
    the wrong number of worlds, is an engine defect, refused here rather than drawn from
    the global generator.
    """
    if draws is not None:
        if draws.worlds != worlds:
            raise RuntimeError(f"Engine defect: {label} ran with draws for {draws.worlds} worlds, not {worlds}")
        return
    served = EVERY_REQUIREMENT - {REQUIRES_RANDOM}
    for expression in expressions:
        call = unserved_requirement(expression, served)
        if call is not None:
            raise RuntimeError(f"Engine defect: {label} ran without the instant's draws, but an expression calls {call}")


@dataclass(frozen=True)
class VTCActionWriteProgram:
    """Executable collection of compiled VTC action writes."""

    writes: tuple[CompiledVTCActionWrite, ...]
    symbols: Mapping[str, Symbol] = field(metadata={"identity": False})

    def apply(
        self,
        *,
        actions: torch.Tensor,
        vfs_state: Mapping[str, torch.Tensor],
        bars_state: Mapping[str, torch.Tensor],
        active_mask: torch.Tensor,
        device: torch.device,
        draws: DrawInstant | None,
    ) -> VTCWriteResult:
        """Apply compiled VTC writes to a VFS state snapshot using action and active-agent masks.

        ``draws`` is the instant's counter-based draws (``townlet.vfs.random_draws``); a write
        that samples draws from its own sites (``draw_site``), one value per agent row. None
        only when no write samples (``_require_draws``).
        """
        if actions.shape != active_mask.shape:
            raise ValueError(f"actions shape {tuple(actions.shape)} must match active_mask shape {tuple(active_mask.shape)}")
        _require_draws(
            (ast for write in self.writes for ast in (write.expression_ast, write.condition_ast) if ast is not None),
            draws,
            actions.shape[0],
            "VTC action writes",
        )

        # Bar names and variable ids are disjoint: the universe compiler's symbol
        # table refuses the collision (SYMBOL_METER_COLLISION).
        updated = {name: value.to(device=device).clone() for name, value in vfs_state.items()}
        updated.update({bar_name: value.to(device=device).clone() for bar_name, value in bars_state.items()})
        bar_names = set(bars_state)
        actions_on_device = actions.to(device=device)
        active_mask_on_device = active_mask.to(device=device)

        attempted_targets: set[str] = set()
        written_meter_rows: dict[str, torch.Tensor] = {}
        for phase_writes in self._iter_phase_groups():
            phase_snapshot = dict(updated)
            phase_effects = self._compute_phase_effects(
                phase_writes=phase_writes,
                phase_snapshot=phase_snapshot,
                bar_names=bar_names,
                actions=actions_on_device,
                active_mask=active_mask_on_device,
                device=device,
                draws=draws,
            )
            attempted_targets.update(effect.write.variable_id for effect in phase_effects if bool(effect.write_mask.any()))
            for effect in phase_effects:
                _record_written_meter_rows(written_meter_rows, effect.write.variable_id, effect.write_mask, bar_names)
            updated = self._commit_phase_effects(phase_snapshot, phase_effects)

        return VTCWriteResult(updated, frozenset(attempted_targets), written_meter_rows)

    def _iter_phase_groups(self) -> list[tuple[CompiledVTCActionWrite, ...]]:
        phase_groups: list[tuple[CompiledVTCActionWrite, ...]] = []
        current_phase: str | None = None
        current_group: list[CompiledVTCActionWrite] = []

        for write in self.writes:
            if current_phase is None:
                current_phase = write.phase
            if write.phase != current_phase:
                phase_groups.append(tuple(current_group))
                current_group = []
                current_phase = write.phase
            current_group.append(write)

        if current_group:
            phase_groups.append(tuple(current_group))
        return phase_groups

    def _compute_phase_effects(
        self,
        *,
        phase_writes: Sequence[CompiledVTCActionWrite],
        phase_snapshot: Mapping[str, torch.Tensor],
        bar_names: set[str],
        actions: torch.Tensor,
        active_mask: torch.Tensor,
        device: torch.device,
        draws: DrawInstant | None,
    ) -> tuple[_VTCActionWriteEffect, ...]:
        phase_effects: list[_VTCActionWriteEffect] = []
        context_vfs = dict(phase_snapshot)
        context_vfs[ENGINE_AGENT_ID] = torch.arange(actions.shape[0], device=device)
        frame = Frame(actions.shape[0], ())
        context_vfs.update({f"bar.{name}": phase_snapshot[name] for name in bar_names})
        context = ExecutionContext(
            frame,
            bind_reads(frame, self.symbols, context_vfs),
            device,
            None,
            None,
            None,
            None,
            None,
            substrate=None,
            meter_bounds=None,
            interactions=None,
        )
        evaluator = Evaluator(frame, context)

        for write in phase_writes:
            if write.variable_id not in phase_snapshot:
                raise KeyError(f"VTC action write targets unknown VFS variable '{write.variable_id}'")

            target_snapshot = phase_snapshot[write.variable_id]
            if write.draw_site is not None:
                assert draws is not None  # _require_draws
                context.draws = draws.stream(f"{write.draw_site}:condition", (draws.worlds,))
            write_mask = self._build_write_mask(write, actions, active_mask, evaluator)
            if write.draw_site is not None:
                assert draws is not None
                context.draws = draws.stream(f"{write.draw_site}:expression", (draws.worlds,))
            expression_value = evaluator.settled_live(
                write.expression_ast, site=f"action {write.action_name} {write.telemetry_label} expression", live=write_mask
            )
            context.draws = None
            phase_effects.append(
                _VTCActionWriteEffect(
                    write=write,
                    expression_value=self._coerce_expression_tensor(expression_value, target_snapshot, actions, write),
                    write_mask=write_mask,
                )
            )

        return tuple(phase_effects)

    def _commit_phase_effects(
        self,
        phase_snapshot: Mapping[str, torch.Tensor],
        phase_effects: Sequence[_VTCActionWriteEffect],
    ) -> dict[str, torch.Tensor]:
        phase_values = dict(phase_snapshot)
        priority_state: dict[str, torch.Tensor] = {}

        for effect in phase_effects:
            phase_value = phase_values[effect.write.variable_id]
            phase_values[effect.write.variable_id] = self._apply_composed_write(
                write=effect.write,
                phase_value=phase_value,
                expression_value=effect.expression_value,
                write_mask=effect.write_mask,
                priority_state=priority_state,
            )

        return phase_values

    def _apply_composed_write(
        self,
        *,
        write: CompiledVTCActionWrite,
        phase_value: torch.Tensor,
        expression_value: torch.Tensor,
        write_mask: torch.Tensor,
        priority_state: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        # The compiler admits a claim composition only as an affordance occupancy claim.
        if write.composition == "claim_if_free":
            return self._apply_affordance_claim_if_free(write, phase_value, expression_value, write_mask)
        if write.composition == "capacity_claim":
            return self._apply_affordance_capacity_claim(write, phase_value, expression_value, write_mask)

        candidate = self._compose_candidate(write, phase_value, expression_value)
        broadcast_mask = self._broadcast_agent_mask(write_mask, phase_value, write)
        # The composed value is checked before any clamp, as `clamp(x + y, ...)` would be.
        require_finite_written(
            candidate,
            broadcast_mask,
            site=f"action {write.action_name} {write.telemetry_label} {write.composition} write to {write.variable_id}",
        )
        candidate = self._apply_optional_clamp(write, candidate)

        if write.composition == "priority_write":
            return self._apply_priority_write(write, phase_value, candidate, write_mask, priority_state)

        return cast(torch.Tensor, vtc_kernels.apply_masked_candidate(phase_value, candidate, broadcast_mask))

    def _compose_candidate(self, write: CompiledVTCActionWrite, phase_value: torch.Tensor, expression_value: torch.Tensor) -> torch.Tensor:
        # expression_value is already storage-typed (_coerce_expression_tensor).
        expression = expression_value
        if write.composition in {"overwrite", "last_write_wins", "priority_write", "clamp"}:
            return expression
        if write.composition == "additive_delta":
            return phase_value + expression
        if write.composition == "multiplicative_modifier":
            return phase_value * expression
        if write.composition == "min":
            return torch.minimum(phase_value, expression)
        if write.composition == "max":
            return torch.maximum(phase_value, expression)
        raise NotImplementedError(f"VTC action write composition '{write.composition}' is not implemented yet")

    @staticmethod
    def _capacity_from_clamp(write: CompiledVTCActionWrite) -> int:
        assert write.clamp is not None
        capacity_value = write.clamp[1]
        capacity = int(capacity_value)
        if capacity < 0 or float(capacity) != float(capacity_value):
            raise ValueError(f"VTC capacity_claim write '{write.telemetry_label}' requires non-negative integer clamp high")
        return capacity

    def _apply_affordance_claim_if_free(
        self,
        write: CompiledVTCActionWrite,
        phase_value: torch.Tensor,
        expression_value: torch.Tensor,
        write_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Each world's claimant takes its own world's source-affordance row when that row is free.

        Affordance state is per world (S1: storage ``[worlds, affordances, ...]``), and a
        world has one agent, so a claim never contends with another world's: there is
        no cross-world "lower index wins".
        """
        affordance_index = self._require_affordance_index(write, phase_value)
        rows = phase_value[:, affordance_index]  # [worlds, ...]
        claim = write_mask.bool() & self._row_free_for_claim(rows)
        candidate = phase_value.clone()
        candidate[:, affordance_index] = torch.where(self._broadcast_rows(claim, rows), expression_value, rows)
        return candidate

    def _apply_affordance_capacity_claim(
        self,
        write: CompiledVTCActionWrite,
        phase_value: torch.Tensor,
        expression_value: torch.Tensor,
        write_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Each world's claimant takes the first free slot of its own world's source affordance."""
        if write.clamp is None:
            raise ValueError(f"VTC capacity_claim write '{write.telemetry_label}' requires clamp high to declare capacity")
        if phase_value.dim() < 3:
            raise ValueError(
                f"VTC affordance capacity_claim write '{write.telemetry_label}' requires target shape [worlds, affordances, slots, ...]"
            )

        affordance_index = self._require_affordance_index(write, phase_value)
        capacity = self._capacity_from_clamp(write)
        if capacity > phase_value.shape[2]:
            raise ValueError(
                f"VTC affordance capacity_claim write '{write.telemetry_label}' declares capacity {capacity} "
                f"but target only has {phase_value.shape[2]} slots"
            )
        if capacity == 0:
            return phase_value

        slots = phase_value[:, affordance_index, :capacity]  # [worlds, capacity, ...]
        free = self._slot_free_per_world(slots)  # [worlds, capacity]
        has_free = free.any(dim=1)
        first_free = torch.argmax(free.to(torch.int8), dim=1)  # first True per world
        claim = write_mask.bool() & has_free
        chosen = torch.zeros_like(free)
        chosen[torch.arange(free.shape[0], device=free.device), first_free] = True
        chosen &= claim.unsqueeze(1)
        payload = expression_value.unsqueeze(1).expand_as(slots)
        candidate = phase_value.clone()
        candidate[:, affordance_index, :capacity] = torch.where(self._broadcast_rows(chosen, slots), payload, slots)
        return candidate

    @staticmethod
    def _broadcast_rows(mask: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """`mask` with trailing singleton axes added until it broadcasts over `target`."""
        while mask.dim() < target.dim():
            mask = mask.unsqueeze(-1)
        return mask

    @staticmethod
    def _slot_free_per_world(slots: torch.Tensor) -> torch.Tensor:
        """Free slots ``[worlds, capacity]`` of a ``[worlds, capacity, ...]`` slot block."""
        if slots.dim() == 2:
            return ~slots if slots.dtype == torch.bool else slots < 0
        if slots.dtype == torch.bool:
            return ~slots.flatten(start_dim=2).any(dim=2)
        return (slots < 0).flatten(start_dim=2).all(dim=2)

    @staticmethod
    def _targets_affordance_occupancy(write: CompiledVTCActionWrite) -> bool:
        # The compiler admits an affordance-scoped target only as an occupancy claim.
        return write.target_scope == VariableScope.AFFORDANCE

    @staticmethod
    def _require_affordance_index(write: CompiledVTCActionWrite, target: torch.Tensor) -> int:
        if write.affordance_index is None:
            raise ValueError(f"VTC affordance occupancy write '{write.telemetry_label}' has no source affordance index")
        if target.dim() < 2:
            raise ValueError(
                f"VTC affordance occupancy write '{write.telemetry_label}' needs [worlds, affordances, ...] storage, "
                f"got shape {tuple(target.shape)}"
            )
        if write.affordance_index < 0 or write.affordance_index >= target.shape[1]:
            raise ValueError(
                f"VTC affordance occupancy write '{write.telemetry_label}' source affordance index {write.affordance_index} "
                f"is outside target extent {target.shape[1]}"
            )
        return write.affordance_index

    @staticmethod
    def _row_free_for_claim(value: torch.Tensor) -> torch.Tensor:
        if value.dtype == torch.bool:
            return ~VTCActionWriteProgram._row_any(value)
        return VTCActionWriteProgram._row_all(value < 0)

    @staticmethod
    def _row_all(mask: torch.Tensor) -> torch.Tensor:
        if mask.dim() <= 1:
            return mask.bool()
        return mask.bool().flatten(start_dim=1).all(dim=1)

    @staticmethod
    def _row_any(mask: torch.Tensor) -> torch.Tensor:
        if mask.dim() <= 1:
            return mask.bool()
        return mask.bool().flatten(start_dim=1).any(dim=1)

    @staticmethod
    def _apply_optional_clamp(write: CompiledVTCActionWrite, value: torch.Tensor) -> torch.Tensor:
        return _clamp_in_dtype(value, write.clamp)

    def _apply_priority_write(
        self,
        write: CompiledVTCActionWrite,
        phase_value: torch.Tensor,
        candidate: torch.Tensor,
        write_mask: torch.Tensor,
        priority_state: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        current_priority = priority_state.get(write.variable_id)
        if current_priority is None:
            current_priority = torch.full(write_mask.shape, -1, device=write_mask.device, dtype=torch.long)

        write_priority = torch.full(write_mask.shape, write.priority, device=write_mask.device, dtype=torch.long)
        winning_mask = write_mask & (write_priority >= current_priority)
        priority_state[write.variable_id] = torch.where(winning_mask, write_priority, current_priority)
        broadcast_mask = self._broadcast_agent_mask(winning_mask, phase_value, write)
        return cast(torch.Tensor, vtc_kernels.apply_masked_candidate(phase_value, candidate, broadcast_mask))

    def _build_write_mask(
        self,
        write: CompiledVTCActionWrite,
        actions: torch.Tensor,
        active_mask: torch.Tensor,
        evaluator: Evaluator,
    ) -> torch.Tensor:
        action_mask = actions == write.action_id
        write_mask = action_mask & active_mask.bool()
        if write.condition_ast is None:
            return write_mask

        condition = evaluator.settled_live(
            write.condition_ast, site=f"action {write.action_name} {write.telemetry_label} condition", live=write_mask
        )
        condition_mask = self._coerce_condition_mask(condition, actions, write)
        return write_mask & condition_mask

    @staticmethod
    def _coerce_condition_mask(condition: torch.Tensor, actions: torch.Tensor, write: CompiledVTCActionWrite) -> torch.Tensor:
        condition = to_storage_dtype(condition, torch.bool, f"Condition for VTC action write '{write.telemetry_label}'")
        if condition.shape != actions.shape:
            raise ValueError(
                f"Condition for VTC action write '{write.telemetry_label}' produced shape {tuple(condition.shape)}, "
                f"expected {tuple(actions.shape)}"
            )
        return condition.to(device=actions.device)

    @staticmethod
    def _coerce_expression_tensor(
        value: torch.Tensor,
        target: torch.Tensor,
        actions: torch.Tensor,
        write: CompiledVTCActionWrite,
    ) -> torch.Tensor:
        value = to_storage_dtype(value, target.dtype, f"Expression for VTC action write '{write.telemetry_label}'").to(device=target.device)
        if VTCActionWriteProgram._targets_affordance_occupancy(write):
            return VTCActionWriteProgram._coerce_affordance_payload_tensor(value, target, actions, write)
        if _is_constant(write.expression_ast) and target.ndim > 1:
            return value.reshape(*value.shape, *(1,) * (target.ndim - 1)).expand_as(target)
        if value.shape != target.shape:
            raise ValueError(
                f"Expression for VTC action write '{write.telemetry_label}' produced shape {tuple(value.shape)}, "
                f"expected {tuple(target.shape)}"
            )
        return value

    @staticmethod
    def _coerce_affordance_payload_tensor(
        value: torch.Tensor,
        target: torch.Tensor,
        actions: torch.Tensor,
        write: CompiledVTCActionWrite,
    ) -> torch.Tensor:
        """The claimant payload, one per world: ``[worlds, *row]`` (claim) or ``[worlds, *slot]`` (capacity)."""
        if target.dim() < 2:
            raise ValueError(f"VTC affordance occupancy write '{write.telemetry_label}' needs [worlds, affordances, ...] storage")
        if write.composition == "capacity_claim":
            if target.dim() < 3:
                raise ValueError(
                    f"VTC affordance capacity_claim write '{write.telemetry_label}' requires target shape [worlds, affordances, slots, ...]"
                )
            payload_shape = torch.Size((actions.shape[0], *tuple(target.shape[3:])))
        else:
            payload_shape = torch.Size((actions.shape[0], *tuple(target.shape[2:])))

        if value.shape == payload_shape:
            return value
        if value.shape == actions.shape and _is_constant(write.expression_ast):
            return value.reshape(*value.shape, *(1,) * (len(payload_shape) - 1)).expand(payload_shape)

        raise ValueError(
            f"Expression for VTC affordance occupancy write '{write.telemetry_label}' produced shape {tuple(value.shape)}, "
            f"expected claimant payload shape {tuple(payload_shape)}"
        )

    @staticmethod
    def _broadcast_agent_mask(mask: torch.Tensor, target: torch.Tensor, write: CompiledVTCActionWrite) -> torch.Tensor:
        # The compiler admits only agent-axis targets here (ACTION_WRITE_AGENT_AXIS_SCOPES),
        # whose storage leads with the agent axis by construction.
        assert write.target_scope in ACTION_WRITE_AGENT_AXIS_SCOPES, write
        assert target.dim() >= 1 and target.shape[0] == mask.shape[0], (write.telemetry_label, tuple(target.shape))
        broadcast_mask = mask
        while broadcast_mask.dim() < target.dim():
            broadcast_mask = broadcast_mask.unsqueeze(-1)
        return broadcast_mask


@dataclass(frozen=True)
class VTCThresholdCascadeProgram:
    """Executable collection of compiled VTC threshold-delta cascade rules."""

    rules: tuple[CompiledVTCThresholdCascade, ...]

    def apply(
        self,
        *,
        bars_state: Mapping[str, torch.Tensor],
        active_mask: torch.Tensor,
        device: torch.device,
        strength_multiplier: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Apply compiled threshold cascades to a bar state snapshot."""
        if strength_multiplier <= 0:
            raise ValueError("threshold cascade strength_multiplier must be positive")
        if active_mask.dim() != 1:
            raise ValueError(f"active_mask must be rank-1, got shape {tuple(active_mask.shape)}")

        updated = {name: value.to(device=device).clone() for name, value in bars_state.items()}
        active_mask_on_device = active_mask.to(device=device, dtype=torch.bool)

        for phase_rules in self._iter_phase_groups(self.rules):
            phase_snapshot = dict(updated)
            phase_values = dict(updated)

            for rule in phase_rules:
                if rule.variable_id not in phase_values:
                    raise KeyError(f"VTC threshold cascade targets unknown bar '{rule.variable_id}'")
                if rule.source_variable_id not in phase_snapshot:
                    raise KeyError(f"VTC threshold cascade reads unknown bar '{rule.source_variable_id}'")
                if rule.composition != "additive_delta":
                    raise NotImplementedError(f"VTC threshold cascade composition '{rule.composition}' is not scriptable")
                clamp_low, clamp_high = _required_clamp(rule.clamp, rule.telemetry_label)

                target_value = phase_values[rule.variable_id]
                source_value = phase_snapshot[rule.source_variable_id].to(device=device, dtype=target_value.dtype)
                phase_values[rule.variable_id] = vtc_kernels.apply_threshold_cascade(
                    source_value,
                    target_value,
                    active_mask_on_device,
                    rule.cascade_threshold,
                    rule.cascade_strength,
                    strength_multiplier,
                    clamp_low,
                    clamp_high,
                )

            updated = phase_values

        return updated

    @staticmethod
    def _iter_phase_groups(rules: Sequence[CompiledVTCThresholdCascade]) -> list[tuple[CompiledVTCThresholdCascade, ...]]:
        phase_groups: list[tuple[CompiledVTCThresholdCascade, ...]] = []
        current_phase: str | None = None
        current_group: list[CompiledVTCThresholdCascade] = []

        for rule in rules:
            if current_phase is None:
                current_phase = rule.phase
            if rule.phase != current_phase:
                phase_groups.append(tuple(current_group))
                current_group = []
                current_phase = rule.phase
            current_group.append(rule)

        if current_group:
            phase_groups.append(tuple(current_group))
        return phase_groups


@dataclass(frozen=True)
class VTCPassiveDepletionProgram:
    """Executable collection of compiled VTC passive-depletion rules."""

    rules: tuple[CompiledVTCPassiveDepletion, ...]

    def apply(
        self,
        *,
        bars_state: Mapping[str, torch.Tensor],
        active_mask: torch.Tensor,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Apply passive depletion to meter bars using a VTC phase snapshot."""
        if active_mask.dim() != 1:
            raise ValueError(f"active_mask must be rank-1, got shape {tuple(active_mask.shape)}")

        updated = {name: value.to(device=device).clone() for name, value in bars_state.items()}
        active_mask_on_device = active_mask.to(device=device, dtype=torch.bool)

        for phase_rules in self._iter_phase_groups(self.rules):
            phase_values = dict(updated)

            for rule in phase_rules:
                if rule.variable_id not in phase_values:
                    raise KeyError(f"VTC passive depletion targets unknown bar '{rule.variable_id}'")
                if rule.condition_ast is not None:
                    raise NotImplementedError(f"VTC passive depletion condition '{rule.telemetry_label}' is not scriptable")
                if rule.composition != "overwrite":
                    raise NotImplementedError(f"VTC passive depletion composition '{rule.composition}' is not scriptable")
                clamp_low, clamp_high = _required_clamp(rule.clamp, rule.telemetry_label)

                phase_value = phase_values[rule.variable_id]
                if phase_value.shape != active_mask_on_device.shape:
                    raise ValueError(f"VTC passive depletion bar '{rule.variable_id}' must have one value per world")
                phase_values[rule.variable_id] = vtc_kernels.apply_passive_depletion(
                    phase_value,
                    active_mask_on_device,
                    rule.passive_rate,
                    rule.recovery_rate,
                    clamp_low,
                    clamp_high,
                )

            updated = phase_values

        return updated

    @staticmethod
    def _iter_phase_groups(rules: Sequence[CompiledVTCPassiveDepletion]) -> list[tuple[CompiledVTCPassiveDepletion, ...]]:
        phase_groups: list[tuple[CompiledVTCPassiveDepletion, ...]] = []
        current_phase: str | None = None
        current_group: list[CompiledVTCPassiveDepletion] = []

        for rule in rules:
            if current_phase is None:
                current_phase = rule.phase
            if rule.phase != current_phase:
                phase_groups.append(tuple(current_group))
                current_group = []
                current_phase = rule.phase
            current_group.append(rule)

        if current_group:
            phase_groups.append(tuple(current_group))
        return phase_groups


@dataclass(frozen=True)
class VTCBoundsClampProgram:
    """Executable collection of compiled bounds-invariant rules.

    Bounds are declarations about the state, not about a write, so `apply` takes no
    active mask: a dead agent's meter is still required to sit inside its declared
    bounds, and clamping an already-in-bounds value is the identity.
    """

    rules: tuple[CompiledVTCBoundsClamp, ...]

    def apply(
        self,
        *,
        bars_state: Mapping[str, torch.Tensor],
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Clamp every ruled meter into its declared bounds; touch nothing else."""
        updated = {name: value.to(device=device).clone() for name, value in bars_state.items()}
        for rule in self.rules:
            if rule.variable_id not in updated:
                raise KeyError(f"VTC bounds clamp targets unknown bar '{rule.variable_id}'")
            clamp_low, clamp_high = _required_clamp(rule.clamp, rule.telemetry_label)
            updated[rule.variable_id] = torch.clamp(updated[rule.variable_id], min=clamp_low, max=clamp_high)
        return updated


@dataclass(frozen=True)
class VTCModulationProgram:
    """Executable collection of compiled VTC affordance modulation rules."""

    rules: tuple[CompiledVTCModulation, ...]

    def compute_affordance_multiplier(
        self,
        affordance_name: str,
        bars_state: Mapping[str, torch.Tensor],
        *,
        active_mask: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Compute the composed multiplier for an affordance from compiled modulation rules."""
        if active_mask.dim() != 1:
            raise ValueError(f"active_mask must be rank-1, got shape {tuple(active_mask.shape)}")

        bars_on_device = {name: value.to(device=device) for name, value in bars_state.items()}
        dtype = self._infer_dtype(bars_on_device)
        active_mask_on_device = active_mask.to(device=device, dtype=torch.bool)
        multiplier = torch.ones(active_mask_on_device.shape, device=device, dtype=dtype)
        matching_rules = tuple(rule for rule in self.rules if rule.target_affordance_id == affordance_name)

        for phase_rules in self._iter_phase_groups(matching_rules):
            phase_value = multiplier
            phase_snapshot = dict(bars_on_device)

            for rule in phase_rules:
                if rule.source_variable_id not in phase_snapshot:
                    raise KeyError(f"VTC modulation reads unknown bar '{rule.source_variable_id}'")
                if rule.condition_ast is not None:
                    raise NotImplementedError(f"VTC modulation condition '{rule.telemetry_label}' is not scriptable")
                if rule.composition != "multiplicative_modifier":
                    raise NotImplementedError(f"VTC modulation composition '{rule.composition}' is not scriptable")
                clamp_low, clamp_high = _required_clamp(rule.clamp, rule.telemetry_label)

                source_value = phase_snapshot[rule.source_variable_id].to(device=device, dtype=phase_value.dtype)
                phase_value = vtc_kernels.apply_modulation_multiplier(
                    phase_value,
                    source_value,
                    active_mask_on_device,
                    rule.modulation_threshold,
                    rule.min_multiplier,
                    clamp_low,
                    clamp_high,
                )

            multiplier = phase_value

        return torch.where(active_mask_on_device, multiplier, torch.zeros_like(multiplier))

    @staticmethod
    def _infer_dtype(bars_state: Mapping[str, torch.Tensor]) -> torch.dtype:
        if not bars_state:
            return torch.float32
        first_bar = next(iter(bars_state.values()))
        return first_bar.dtype if first_bar.is_floating_point() else torch.float32

    @staticmethod
    def _iter_phase_groups(rules: Sequence[CompiledVTCModulation]) -> list[tuple[CompiledVTCModulation, ...]]:
        phase_groups: list[tuple[CompiledVTCModulation, ...]] = []
        current_phase: str | None = None
        current_group: list[CompiledVTCModulation] = []

        for rule in rules:
            if current_phase is None:
                current_phase = rule.phase
            if rule.phase != current_phase:
                phase_groups.append(tuple(current_group))
                current_group = []
                current_phase = rule.phase
            current_group.append(rule)

        if current_group:
            phase_groups.append(tuple(current_group))
        return phase_groups


@dataclass(frozen=True)
class VTCAffordanceGateProgram:
    """Executable collection of compiled VTC operating-hour gates."""

    rules: tuple[CompiledVTCAffordanceGate, ...]

    def is_affordance_open(self, affordance_name: str, *, time_of_day: int | float | torch.Tensor, device: torch.device) -> bool:
        """Return whether one affordance is open for the current temporal state."""
        values = self.compute(time_of_day=time_of_day, device=device)
        try:
            value = values[affordance_name]
        except KeyError as exc:
            raise KeyError(f"VTC affordance gates have no rule for affordance '{affordance_name}'") from exc
        if value.numel() != 1:
            raise ValueError(f"VTC affordance gate for '{affordance_name}' produced non-scalar shape {tuple(value.shape)}")
        return bool(value.item())

    def compute(self, *, time_of_day: int | float | torch.Tensor, device: torch.device) -> dict[str, torch.Tensor]:
        """Evaluate all operating-hour gates from the VTC temporal snapshot."""
        time_tensor = self._time_tensor(time_of_day, device=device)
        frame = Frame(1, ())
        symbols = Namespace(variables=(), meters=(), item_profiles={}).entries(ENGINE_TEMPORAL)
        reads = bind_reads(frame, symbols, {"temporal.time_of_day": time_tensor.reshape(1)})
        context = ExecutionContext(frame, reads, device, None, None, None, None, None, substrate=None, meter_bounds=None, interactions=None)
        evaluator = Evaluator(frame, context)
        values: dict[str, torch.Tensor] = {}
        for rule in self.rules:
            value = evaluator.settled_live(rule.expression_ast, site=f"affordance gate {rule.telemetry_label}", live=None).to(
                device=device, dtype=torch.bool
            )
            if value.numel() != 1:
                raise ValueError(f"VTC affordance gate '{rule.telemetry_label}' produced non-scalar shape {tuple(value.shape)}")
            values[rule.target_affordance_id] = value.reshape(())
        return values

    @staticmethod
    def _time_tensor(time_of_day: int | float | torch.Tensor, *, device: torch.device) -> torch.Tensor:
        if isinstance(time_of_day, torch.Tensor):
            if time_of_day.numel() != 1:
                raise ValueError(f"time_of_day must be scalar, got shape {tuple(time_of_day.shape)}")
            return time_of_day.to(device=device, dtype=torch.float32).reshape(())
        return torch.tensor(float(time_of_day), device=device, dtype=torch.float32)


@dataclass(frozen=True)
class VTCInteractionProgressProgram:
    """Executable collection of compiled VTC multi-tick progress and completion rules."""

    progress_rules: tuple[CompiledVTCInteractionProgress, ...]
    completion_bonus_rules: tuple[CompiledVTCInteractionCompletionBonus, ...]

    def apply(
        self,
        *,
        interaction_affordances: Mapping[int, str],
        positions: torch.Tensor,
        interaction_progress: torch.Tensor,
        last_affordances: Sequence[str | None],
        last_positions: torch.Tensor,
        active_mask: torch.Tensor,
        device: torch.device,
    ) -> VTCInteractionProgressResult:
        """Advance multi-tick interaction progress using compiled VTC duration rules."""
        self._validate_apply_inputs(
            positions=positions,
            interaction_progress=interaction_progress,
            last_affordances=last_affordances,
            last_positions=last_positions,
            active_mask=active_mask,
        )

        positions_on_device = positions.to(device=device)
        last_positions_on_device = last_positions.to(device=device)
        previous_progress = interaction_progress.to(device=device, dtype=torch.long)
        active = active_mask.to(device=device, dtype=torch.bool)

        next_progress = torch.zeros_like(previous_progress)
        ticks_done = torch.zeros_like(previous_progress)
        completion_mask = torch.zeros(previous_progress.shape, device=device, dtype=torch.bool)
        next_last_affordances: list[str | None] = [None] * previous_progress.shape[0]
        next_last_positions = last_positions_on_device.clone()

        normalized_interactions = self._normalize_interaction_affordances(interaction_affordances, previous_progress.shape[0])
        for agent_idx in range(previous_progress.shape[0]):
            if not bool(active[agent_idx].item()):
                next_progress[agent_idx] = previous_progress[agent_idx]
                next_last_affordances[agent_idx] = last_affordances[agent_idx]
                next_last_positions[agent_idx] = last_positions_on_device[agent_idx]
                continue

            affordance_name = normalized_interactions.get(agent_idx)
            if affordance_name is None:
                next_last_positions[agent_idx] = positions_on_device[agent_idx]
                continue

            rule = self._rule_for_affordance(affordance_name)
            same_affordance = last_affordances[agent_idx] == affordance_name
            same_position = torch.equal(last_positions_on_device[agent_idx], positions_on_device[agent_idx])
            candidate_ticks = (
                previous_progress[agent_idx] + 1
                if same_affordance and same_position
                else torch.tensor(
                    1,
                    device=device,
                    dtype=torch.long,
                )
            )
            ticks_done[agent_idx] = candidate_ticks

            if int(candidate_ticks.item()) >= rule.duration_ticks:
                completion_mask[agent_idx] = True
                next_last_affordances[agent_idx] = None
            else:
                next_progress[agent_idx] = candidate_ticks
                next_last_affordances[agent_idx] = affordance_name

            next_last_positions[agent_idx] = positions_on_device[agent_idx]

        return VTCInteractionProgressResult(
            interaction_progress=next_progress,
            ticks_done=ticks_done,
            completion_mask=completion_mask,
            last_affordances=next_last_affordances,
            last_positions=next_last_positions,
        )

    def has_multi_tick_affordances(self) -> bool:
        """Return whether this program contains any multi-tick affordance rules."""
        return bool(self.progress_rules)

    def contains_affordance(self, affordance_name: str) -> bool:
        """Return whether an affordance has VTC multi-tick progress semantics."""
        return any(rule.target_affordance_id == affordance_name for rule in self.progress_rules)

    @staticmethod
    def _validate_apply_inputs(
        *,
        positions: torch.Tensor,
        interaction_progress: torch.Tensor,
        last_affordances: Sequence[str | None],
        last_positions: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> None:
        if interaction_progress.dim() != 1:
            raise ValueError(f"interaction_progress must be rank-1, got shape {tuple(interaction_progress.shape)}")
        if active_mask.shape != interaction_progress.shape:
            raise ValueError(
                f"active_mask shape {tuple(active_mask.shape)} must match interaction_progress shape "
                f"{tuple(interaction_progress.shape)}"
            )
        if positions.shape[0] != interaction_progress.shape[0]:
            raise ValueError(
                f"positions leading dimension {positions.shape[0]} must match interaction batch {interaction_progress.shape[0]}"
            )
        if last_positions.shape != positions.shape:
            raise ValueError(f"last_positions shape {tuple(last_positions.shape)} must match positions shape {tuple(positions.shape)}")
        if len(last_affordances) != interaction_progress.shape[0]:
            raise ValueError(
                f"last_affordances length {len(last_affordances)} must match interaction batch {interaction_progress.shape[0]}"
            )

    @staticmethod
    def _normalize_interaction_affordances(interaction_affordances: Mapping[int, str], batch_size: int) -> dict[int, str]:
        normalized: dict[int, str] = {}
        for raw_idx, affordance_name in interaction_affordances.items():
            agent_idx = int(raw_idx)
            if agent_idx < 0 or agent_idx >= batch_size:
                raise ValueError(f"Interaction agent index {agent_idx} is outside batch size {batch_size}")
            normalized[agent_idx] = affordance_name
        return normalized

    def _rule_for_affordance(self, affordance_name: str) -> CompiledVTCInteractionProgress:
        for rule in self.progress_rules:
            if rule.target_affordance_id == affordance_name:
                return rule
        raise KeyError(f"VTC interaction progress has no rule for affordance '{affordance_name}'")


@dataclass(frozen=True)
class VTCTransitionRuleProgram:
    """Executable collection of compiled VTC transition rules."""

    rules: tuple[CompiledVTCTransitionRule, ...]
    symbols: Mapping[str, Symbol] = field(metadata={"identity": False})

    @property
    def reads_actions(self) -> bool:
        """Whether any rule reads this step's actions (``acted()``)."""
        return any(
            _calls_requiring(ast, REQUIRES_ACTIONS) > 0
            for rule in self.rules
            for ast in (rule.expression_ast, rule.condition_ast)
            if ast is not None
        )

    def apply(
        self,
        *,
        vfs_state: Mapping[str, torch.Tensor],
        active_mask: torch.Tensor,
        device: torch.device,
        draws: DrawInstant | None,
        interactions: InteractionSlots | None,
        bars_state: Mapping[str, torch.Tensor] | None = None,
    ) -> VTCWriteResult:
        """Apply compiled transition-rule writes using phase snapshots and masked commits.

        A meter bar is a rule target like an agent variable (``bar.<m>`` resolves to
        agent-scoped ``scalar`` storage): bars join the snapshot, exactly as in
        ``VTCActionWriteProgram.apply``, and the result carries every bar and variable.
        The caller splits them (``_split_vfs_and_bars``) and holds each written meter to its
        declared bounds at the phase commit (``VTCTransitionRunner._clamp_written_meters``);
        the compiler refuses a meter rule scheduled after ``clamp_and_validate``.

        ``draws`` is the instant's counter-based draws (``townlet.vfs.random_draws``); a rule
        write that samples draws from its own sites (``draw_site``) over the full shape of its
        target's rows (per world, or per ``[world, affordance]``); the rule-level condition's
        draws are shared by every write of the rule. None only when no rule samples.

        ``interactions`` is this step's actions and interactions (``acted()``,
        ``interacted()``, ``completed()``) for the rules with per-world targets; None only
        when no rule reads them.
        """
        if active_mask.dim() != 1:
            raise ValueError(f"active_mask must be rank-1, got shape {tuple(active_mask.shape)}")
        _require_draws(
            (ast for rule in self.rules for ast in (rule.expression_ast, rule.condition_ast) if ast is not None),
            draws,
            active_mask.shape[0],
            "VTC transition rules",
        )

        bars = {} if bars_state is None else dict(bars_state)
        # Bar names and variable ids are disjoint: the universe compiler's symbol
        # table refuses the collision (SYMBOL_METER_COLLISION).
        updated = {name: value.to(device=device).clone() for name, value in vfs_state.items()}
        updated.update({bar_name: value.to(device=device).clone() for bar_name, value in bars.items()})
        bar_names = frozenset(bars)

        active = active_mask.to(device=device, dtype=torch.bool)
        attempted_targets: set[str] = set()
        written_meter_rows: dict[str, torch.Tensor] = {}
        for phase_rules in self._iter_phase_groups(self.rules):
            phase_snapshot = dict(updated)
            phase_effects = self._compute_phase_effects(
                phase_rules=phase_rules,
                phase_snapshot=phase_snapshot,
                bar_names=bar_names,
                active_mask=active,
                device=device,
                draws=draws,
                interactions=interactions,
            )
            attempted_targets.update(effect.rule.variable_id for effect in phase_effects if bool(effect.write_mask.any()))
            for effect in phase_effects:
                _record_written_meter_rows(written_meter_rows, effect.rule.variable_id, effect.write_mask, bar_names)
            updated = self._commit_phase_effects(phase_snapshot, phase_effects)

        return VTCWriteResult(updated, frozenset(attempted_targets), written_meter_rows)

    @staticmethod
    def _iter_phase_groups(rules: Sequence[CompiledVTCTransitionRule]) -> list[tuple[CompiledVTCTransitionRule, ...]]:
        phase_groups: list[tuple[CompiledVTCTransitionRule, ...]] = []
        current_phase: str | None = None
        current_group: list[CompiledVTCTransitionRule] = []

        for rule in rules:
            if current_phase is None:
                current_phase = rule.phase
            if rule.phase != current_phase:
                phase_groups.append(tuple(current_group))
                current_group = []
                current_phase = rule.phase
            current_group.append(rule)

        if current_group:
            phase_groups.append(tuple(current_group))
        return phase_groups

    def _compute_phase_effects(
        self,
        *,
        phase_rules: Sequence[CompiledVTCTransitionRule],
        phase_snapshot: Mapping[str, torch.Tensor],
        bar_names: frozenset[str],
        active_mask: torch.Tensor,
        device: torch.device,
        draws: DrawInstant | None,
        interactions: InteractionSlots | None,
    ) -> tuple[_VTCTransitionRuleEffect, ...]:
        phase_effects: list[_VTCTransitionRuleEffect] = []
        context_vfs = {name: value for name, value in phase_snapshot.items() if name not in bar_names}
        context_vfs[ENGINE_AGENT_ID] = torch.arange(active_mask.shape[0], device=device)
        context_vfs.update({f"bar.{name}": phase_snapshot[name] for name in bar_names})
        evaluators: dict[Frame, Evaluator] = {}

        for rule in phase_rules:
            # The compiler resolves every target to declared state (a variable or a meter),
            # and the env snapshots all of it; a miss is an engine defect.
            assert rule.variable_id in phase_snapshot, (rule.telemetry_label, rule.variable_id)

            target_snapshot = phase_snapshot[rule.variable_id]
            row_shape = self._target_row_shape(rule, target_snapshot)
            self._assert_target_shape(rule, target_snapshot, active_mask.shape[0])
            frame = Frame(row_shape[0], row_shape[1:])
            if frame not in evaluators:
                reads = bind_reads(frame, self.symbols, context_vfs)
                # The interaction functions are per world: the compiler refuses them on a
                # target with row axes, so only a per-world frame is handed the slots.
                frame_interactions = interactions
                if frame.rows:
                    frame_interactions = None
                context = ExecutionContext(
                    frame,
                    reads,
                    device,
                    None,
                    None,
                    None,
                    None,
                    None,
                    substrate=None,
                    meter_bounds=None,
                    interactions=frame_interactions,
                )
                evaluators[frame] = Evaluator(frame, context)
            rule_evaluator = evaluators[frame]
            rule_context = rule_evaluator.context
            if rule.draw_site is not None:
                assert draws is not None  # _require_draws
                rule_context.draws = draws.stream_with_shared_prefix(
                    f"{rule.draw_site}:condition",
                    row_shape,
                    shared_site=f"rule:{rule.rule_id}:condition",
                    shared_draws=rule.rule_condition_draws,
                )
            condition_mask = self._build_write_mask(rule, target_snapshot, active_mask, rule_evaluator)
            if rule.draw_site is not None:
                assert draws is not None
                rule_context.draws = draws.stream(f"{rule.draw_site}:expression", row_shape)
            live_rows = condition_mask[(...,) + (0,) * (target_snapshot.ndim - frame.lead)]
            expression_value = rule_evaluator.settled_live(rule.expression_ast, site=f"rule {rule.rule_id} expression", live=live_rows)
            rule_context.draws = None
            phase_effects.append(
                _VTCTransitionRuleEffect(
                    rule=rule,
                    expression_value=self._coerce_expression_tensor(expression_value, target_snapshot, rule, active_mask),
                    write_mask=condition_mask,
                )
            )

        return tuple(phase_effects)

    @staticmethod
    def _target_row_shape(rule: CompiledVTCTransitionRule, target: torch.Tensor) -> tuple[int, ...]:
        """The leading registry axes of the target's rows: ``[worlds]``, or ``[worlds, affordances]``."""
        if rule.target_scope == VariableScope.AFFORDANCE:
            return tuple(int(axis) for axis in target.shape[:2])
        return (int(target.shape[0]),)

    def _commit_phase_effects(
        self,
        phase_snapshot: Mapping[str, torch.Tensor],
        phase_effects: Sequence[_VTCTransitionRuleEffect],
    ) -> dict[str, torch.Tensor]:
        phase_values = dict(phase_snapshot)
        priority_state: dict[str, torch.Tensor] = {}

        for effect in phase_effects:
            phase_value = phase_values[effect.rule.variable_id]
            phase_values[effect.rule.variable_id] = self._apply_composed_write(
                rule=effect.rule,
                phase_value=phase_value,
                expression_value=effect.expression_value,
                write_mask=effect.write_mask,
                priority_state=priority_state,
            )

        return phase_values

    def _apply_composed_write(
        self,
        *,
        rule: CompiledVTCTransitionRule,
        phase_value: torch.Tensor,
        expression_value: torch.Tensor,
        write_mask: torch.Tensor,
        priority_state: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        candidate = self._compose_candidate(rule, phase_value, expression_value)
        # The composed value is checked before any clamp, as `clamp(x + y, ...)` would be.
        require_finite_written(candidate, write_mask, site=f"rule {rule.rule_id} {rule.composition} write to {rule.variable_id}")
        candidate = self._apply_optional_clamp(rule, candidate)

        if rule.composition == "priority_write":
            return self._apply_priority_write(rule, phase_value, candidate, write_mask, priority_state)
        return cast(torch.Tensor, vtc_kernels.apply_masked_candidate(phase_value, candidate, write_mask))

    @staticmethod
    def _compose_candidate(
        rule: CompiledVTCTransitionRule,
        phase_value: torch.Tensor,
        expression_value: torch.Tensor,
    ) -> torch.Tensor:
        # expression_value is already storage-typed (_coerce_expression_tensor).
        expression = expression_value
        if rule.composition in {"overwrite", "last_write_wins", "priority_write", "clamp"}:
            return expression
        if rule.composition == "additive_delta":
            return phase_value + expression
        if rule.composition == "multiplicative_modifier":
            return phase_value * expression
        if rule.composition == "min":
            return torch.minimum(phase_value, expression)
        if rule.composition == "max":
            return torch.maximum(phase_value, expression)
        raise AssertionError(f"VTC transition rule composition '{rule.composition}' is outside RULE_WRITE_COMPOSITIONS")

    @staticmethod
    def _apply_optional_clamp(rule: CompiledVTCTransitionRule, value: torch.Tensor) -> torch.Tensor:
        return _clamp_in_dtype(value, rule.clamp)

    def _apply_priority_write(
        self,
        rule: CompiledVTCTransitionRule,
        phase_value: torch.Tensor,
        candidate: torch.Tensor,
        write_mask: torch.Tensor,
        priority_state: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        current_priority = priority_state.get(rule.variable_id)
        if current_priority is None:
            current_priority = torch.full(write_mask.shape, -1, device=write_mask.device, dtype=torch.long)

        write_priority = torch.full(write_mask.shape, rule.priority, device=write_mask.device, dtype=torch.long)
        winning_mask = write_mask & (write_priority >= current_priority)
        priority_state[rule.variable_id] = torch.where(winning_mask, write_priority, current_priority)
        return cast(torch.Tensor, vtc_kernels.apply_masked_candidate(phase_value, candidate, winning_mask))

    def _build_write_mask(
        self,
        rule: CompiledVTCTransitionRule,
        target: torch.Tensor,
        active_mask: torch.Tensor,
        evaluator: Evaluator,
    ) -> torch.Tensor:
        active_target_mask = self._active_mask_for_target(rule, target, active_mask)
        if rule.condition_ast is None:
            return active_target_mask

        condition = evaluator.settled_live(
            rule.condition_ast,
            site=f"rule {rule.rule_id} condition",
            live=active_mask.reshape(-1, *(1,) * len(evaluator.frame.rows)),
        )
        condition_mask = self._coerce_mask_to_target(condition, target, rule, active_mask)
        return condition_mask & active_target_mask

    @staticmethod
    def _coerce_expression_tensor(
        value: torch.Tensor,
        target: torch.Tensor,
        rule: CompiledVTCTransitionRule,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        return VTCTransitionRuleProgram._coerce_tensor_to_target(
            value,
            target,
            rule,
            active_mask,
            label="Expression",
            dtype=target.dtype,
        )

    @staticmethod
    def _coerce_mask_to_target(
        value: torch.Tensor,
        target: torch.Tensor,
        rule: CompiledVTCTransitionRule,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        return VTCTransitionRuleProgram._coerce_tensor_to_target(
            value,
            target,
            rule,
            active_mask,
            label="Condition",
            dtype=torch.bool,
        )

    @staticmethod
    def _coerce_tensor_to_target(
        value: torch.Tensor,
        target: torch.Tensor,
        rule: CompiledVTCTransitionRule,
        active_mask: torch.Tensor,
        *,
        label: str,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        value_on_device = to_storage_dtype(value, dtype, f"{label} for VTC transition rule '{rule.telemetry_label}'").to(
            device=target.device
        )
        rows = VTCTransitionRuleProgram._target_row_shape(rule, target)
        if label == "Condition" and value_on_device.shape == rows:
            return value_on_device.reshape(*rows, *(1,) * (target.ndim - len(rows))).expand_as(target)
        if value_on_device.shape == target.shape:
            return value_on_device
        if value_on_device.shape == rows and _is_constant(rule.expression_ast):
            return value_on_device.reshape(*rows, *(1,) * (target.ndim - len(rows))).expand_as(target)

        raise ValueError(
            f"{label} for VTC transition rule '{rule.telemetry_label}' produced shape {tuple(value.shape)} for "
            f"{rule.target_scope.value}-scope target shape {tuple(target.shape)}; the compiled shape proof admits none such"
        )

    @staticmethod
    def _active_mask_for_target(
        rule: CompiledVTCTransitionRule,
        target: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        active = active_mask.to(device=target.device, dtype=torch.bool)
        num_agents = active.shape[0]
        # Every rule target scope leads with the batch axis (the compiler admits no other):
        # an agent row, or a world's global or affordance rows (S1), each advancing while
        # its own agent is active.
        assert rule.target_scope in BATCH_AXIS_SCOPES, rule
        VTCTransitionRuleProgram._assert_target_shape(rule, target, num_agents)
        agent_mask = active
        while agent_mask.dim() < target.dim():
            agent_mask = agent_mask.unsqueeze(-1)
        return agent_mask.expand_as(target)

    @staticmethod
    def _assert_target_shape(rule: CompiledVTCTransitionRule, target: torch.Tensor, num_agents: int) -> None:
        """The declared scope fixes the leading axis; storage that disagrees is a registry defect."""
        assert target.dim() >= 1 and int(target.shape[0]) == num_agents, (
            f"VTC transition rule '{rule.telemetry_label}' targets {rule.target_scope.value}-scope "
            f"'{rule.variable_id}' with storage shape {tuple(target.shape)}; expected a leading batch axis of {num_agents}"
        )


#: Transition-rule write compositions. The occupancy claims (``claim_if_free``,
#: ``capacity_claim``) are action-write only: a rule has no claimant and no source affordance.
RULE_WRITE_COMPOSITIONS: tuple[str, ...] = (
    "overwrite",
    "additive_delta",
    "multiplicative_modifier",
    "min",
    "max",
    "clamp",
    "priority_write",
    "last_write_wins",
)


def compile_vtc_transition_rules(
    rules: Sequence[VTCTransitionRuleSource | Mapping[str, Any]],
    targets: Mapping[str, VTCWriteTarget],
) -> VTCTransitionRuleProgram:
    """Compile declarative transition rules into VTC writes."""
    return compile_vtc_transition_rules_with_phase_graph(rules, targets, TransitionPhaseGraph.default())


def compile_vtc_transition_rules_with_phase_graph(
    rules: Sequence[VTCTransitionRuleSource | Mapping[str, Any]],
    targets: Mapping[str, VTCWriteTarget],
    phase_graph: TransitionPhaseGraph,
) -> VTCTransitionRuleProgram:
    return lower_vtc_transition_rules(rules, targets, phase_graph, None, scope_key="rules")


def lower_vtc_transition_rules(
    rules: Sequence[VTCTransitionRuleSource | Mapping[str, Any]],
    targets: Mapping[str, VTCWriteTarget],
    phase_graph: TransitionPhaseGraph,
    checked: Mapping[str, Expr] | None,
    *,
    scope_key: str,
) -> VTCTransitionRuleProgram:
    """Compile relationship/social-state rules using an explicit transition phase graph.

    ``targets`` names every state a rule may read or write with its declared scope and
    type: the scope, never the storage shape, decides how a write is masked and
    broadcast; the type is what the write expression must type-check to.

    ``scope_key`` is the source-map key of the effective ``rules`` declaration
    (``levels/<level>/rules``): a refusal is located at ``<scope_key>:<rule id>`` and each
    checked expression is looked up at ``<scope_key>:rules[<index>]...``.
    """
    namespace = _write_namespace(targets)
    sources = _expression_sources_of(targets)
    schema = namespace.schema(TRANSITION_WRITE)
    compiled_rules: list[CompiledVTCTransitionRule] = []
    refusals: list[VTCWriteRefusal] = []

    for rule_index, raw_rule in enumerate(rules):
        rule = _coerce_transition_rule(raw_rule, rule_index)
        if rule["phase"] not in phase_graph.ordered_phases:
            refusals.append(
                VTCWriteRefusal(
                    origin_key=f"{scope_key}:{rule['rule_id']}",
                    kind="phase",
                    message=f"Transition rule '{rule['rule_id']}' names {_unknown_phase_reason(rule['phase'])}.",
                )
            )
            continue
        for write_index, raw_write in enumerate(rule["writes"]):
            write = _coerce_transition_rule_write(raw_write, rule, write_index)
            if write["phase"] not in phase_graph.ordered_phases:
                refusals.append(
                    VTCWriteRefusal(
                        origin_key=f"{scope_key}:{rule['rule_id']}",
                        kind="phase",
                        message=(
                            f"Transition rule '{rule['rule_id']}' write '{write['telemetry_label']}' is scheduled at "
                            f"{_unknown_phase_reason(write['phase'])}. "
                            f"Transition phases: {', '.join(phase_graph.ordered_phases)}"
                        ),
                    )
                )
                continue
            prefix = f"Transition rule '{rule['rule_id']}' write '{write['telemetry_label']}'"
            target_name, target_refusal = _resolve_write_target(write["variable_id"], namespace, prefix)
            if target_refusal is not None:
                refusals.append(VTCWriteRefusal(origin_key=f"{scope_key}:{rule['rule_id']}", kind="scope", message=target_refusal))
                continue
            assert target_name is not None
            target = targets[target_name]
            if target.meter and phase_graph.sort_key(write["phase"]) > phase_graph.sort_key(METER_BOUNDS_PHASE):
                refusals.append(
                    VTCWriteRefusal(
                        origin_key=f"{scope_key}:{rule['rule_id']}",
                        kind="phase",
                        message=(
                            f"{prefix} writes the meter '{write['variable_id']}' at phase '{write['phase']}', after "
                            f"'{METER_BOUNDS_PHASE}', where every meter is clamped to its declared bounds, so the write "
                            f"could leave the meter outside them. Schedule a meter write at '{METER_BOUNDS_PHASE}' or earlier; "
                            "A terminal sees the resulting meter value after the transition phases."
                        ),
                    )
                )
                continue
            if target.scope not in _RULE_ADMITTED_SHAPES:
                refusals.append(
                    VTCWriteRefusal(
                        origin_key=f"{scope_key}:{rule['rule_id']}",
                        kind="scope",
                        message=f"{prefix} targets {target.scope.value}-scope variable '{target_name}', which has no registry row",
                    )
                )
                continue
            condition = _combined_condition(rule["condition"], write["condition"])
            rule_key = f"{scope_key}:rules[{rule_index}]"
            write_key = f"{rule_key}.writes[{write_index}]"
            try:
                expression_expr = _check_write_expression(
                    write["expression"], f"{write_key}.expression", namespace, checked, TRANSITION_RULE
                )
                rule_predicate = None
                if rule["condition"] is not None:
                    rule_predicate = _check_write_expression(
                        rule["condition"], f"{rule_key}.condition", namespace, checked, TRANSITION_RULE
                    )
                write_predicate = None
                if write["condition"] is not None:
                    write_predicate = _check_write_expression(
                        write["condition"], f"{write_key}.condition", namespace, checked, TRANSITION_RULE
                    )
            except TypeCheckError as exc:
                refusals.append(VTCWriteRefusal(origin_key=f"{scope_key}:{rule['rule_id']}", kind="type", message=f"{prefix}: {exc}"))
                continue
            authored_condition_ast = _combine_checked_predicates(rule_predicate, write_predicate)
            predicates = tuple(operand for operand in (rule_predicate, write_predicate) if operand is not None)
            type_refusal = _write_type_refusal(
                schema,
                checked_expression=expression_expr,
                expression=write["expression"],
                condition_type=next((operand.type for operand in predicates if operand.type != "bool"), None),
                condition=condition,
                target_id=write["variable_id"],
                target_type=target.type,
                composition=write["composition"],
                clamp=write["clamp"],
                prefix=f"Transition rule '{rule['rule_id']}' write '{write['telemetry_label']}'",
            )
            if type_refusal is not None:
                refusals.append(VTCWriteRefusal(origin_key=f"{scope_key}:{rule['rule_id']}", kind="type", message=type_refusal))
                continue
            # From here on the ASTs are the inlined ones: what the rule evaluates (S4).
            inlined = _inline_write_reads(
                sources,
                expression=expression_expr,
                expression_text=write["expression"],
                predicates=predicates,
                condition_text=condition,
                origin_key=write_key,
                prefix=prefix,
            )
            if isinstance(inlined, VTCWriteRefusal):
                refusals.append(inlined)
                continue
            expression_ast, condition_ast = inlined
            payload_refusal = _element_payload_refusal(
                expression_ast=expression_ast,
                expression=write["expression"],
                target_id=write["variable_id"],
                target_type=target.type,
                composition=write["composition"],
                prefix=prefix,
            )
            if payload_refusal is not None:
                refusals.append(VTCWriteRefusal(origin_key=f"{scope_key}:{rule['rule_id']}", kind="type", message=payload_refusal))
                continue
            early_refusal = _interaction_read_before_interactions_refusal(
                phase_graph, phase=write["phase"], asts=(expression_ast, condition_ast), prefix=prefix
            )
            if early_refusal is not None:
                refusals.append(VTCWriteRefusal(origin_key=f"{scope_key}:{rule['rule_id']}", kind="phase", message=early_refusal))
                continue
            admitted_shapes = _RULE_ADMITTED_SHAPES[target.scope]
            shape_refusal = _write_shape_refusal(
                expression_expr=expression_expr,
                expression=write["expression"],
                predicates=predicates,
                condition=condition,
                admitted_expression=admitted_shapes,
                admitted_condition=admitted_shapes,
                target_id=write["variable_id"],
                target_scope=target.scope,
                prefix=f"Transition rule '{rule['rule_id']}' write '{write['telemetry_label']}'",
            )
            if shape_refusal is not None:
                refusals.append(VTCWriteRefusal(origin_key=f"{scope_key}:{rule['rule_id']}", kind="type", message=shape_refusal))
                continue
            compiled_rules.append(
                CompiledVTCTransitionRule(
                    rule_id=rule["rule_id"],
                    effect=write["effect"],
                    variable_id=target_name,
                    expression=write["expression"],
                    expression_ast=expression_ast,
                    condition=condition,
                    condition_ast=condition_ast,
                    composition=write["composition"],
                    phase=write["phase"],
                    priority=write["priority"],
                    clamp=write["clamp"],
                    telemetry_label=write["telemetry_label"],
                    target_scope=target.scope,
                    draw_site=_draw_site(f"rule:{rule['rule_id']}:{write_index}", expression_ast, condition_ast),
                    rule_condition_draws=0 if rule_predicate is None else _draw_count(rule_predicate.ast),
                    authored_expression=expression_expr,
                    authored_condition_ast=authored_condition_ast,
                    reads=_rule_reads(namespace, expression_ast, condition_ast),
                )
            )

    if refusals:
        raise VTCWriteRefusalError(tuple(refusals))
    # The stable sort preserves the authored (rule index, write index) on ties.
    return VTCTransitionRuleProgram(
        tuple(sorted(compiled_rules, key=lambda item: (phase_graph.sort_key(item.phase), item.priority))),
        namespace.entries(TRANSITION_WRITE),
    )


#: Rule fields the compiler used to accept and now refuses: ``reads`` is derived from
#: the ASTs and ``kind`` was a label with no behaviour (VFS round-2 S8). The authored
#: DTO refuses them as unknown keys; this catches a mapping source that bypasses it.
_DELETED_RULE_FIELDS = ("reads", "kind")


def _coerce_transition_rule(rule: VTCTransitionRuleSource | Mapping[str, Any], rule_index: int) -> dict[str, Any]:
    rule_id = str(_config_field(rule, "id", "")).strip()
    if not rule_id:
        raise ValueError("VTC transition rule requires non-empty id")

    for deleted in _DELETED_RULE_FIELDS:
        if _config_field(rule, deleted, None) is not None:
            raise ValueError(
                f"VTC transition rule '{rule_id}' declares '{deleted}', which no longer exists: "
                "a rule's reads are derived from its expression and condition, and a rule has no kind"
            )

    phase = _config_field(rule, "phase", None)
    if phase is None or not str(phase).strip():
        raise ValueError(f"VTC transition rule '{rule_id}' requires explicit phase")

    raw_condition = _config_field(rule, "condition", None)
    condition = None if raw_condition is None else str(raw_condition).strip()
    if condition == "":
        raise ValueError(f"VTC transition rule '{rule_id}' condition must be non-empty when provided")

    raw_writes = _config_field(rule, "writes", None)
    writes = _iter_config_items(raw_writes)
    if not writes:
        raise ValueError(f"VTC transition rule '{rule_id}' requires at least one write")

    raw_priority = _config_field(rule, "priority", None)
    priority = rule_index if raw_priority is None else int(raw_priority)
    if priority < 0:
        raise ValueError(f"VTC transition rule '{rule_id}' priority must be non-negative")

    return {
        "rule_id": rule_id,
        "phase": str(phase),
        "condition": condition,
        "writes": writes,
        "priority": priority,
    }


def _coerce_transition_rule_write(raw_write: Mapping[str, Any] | WriteSpec, rule: Mapping[str, Any], write_index: int) -> dict[str, Any]:
    rule_id = str(rule["rule_id"])
    condition: str | None
    composition: str
    effect: str | None

    if isinstance(raw_write, WriteSpec):
        variable_id = raw_write.variable_id
        expression = raw_write.expression
        condition = raw_write.condition
        composition = raw_write.composition
        phase = raw_write.phase
        priority = raw_write.priority
        clamp = raw_write.clamp
        telemetry_label = raw_write.telemetry_label
        effect = None
    elif isinstance(raw_write, Mapping):
        variable_id = str(raw_write.get("variable_id", "")).strip()
        expression = str(raw_write.get("expression", "")).strip()
        condition_raw = raw_write.get("condition")
        condition = None if condition_raw is None else str(condition_raw).strip()
        composition = str(raw_write.get("composition", "")).strip()
        phase = str(raw_write.get("phase", rule["phase"])).strip()
        raw_priority = raw_write.get("priority")
        priority = int(rule["priority"]) + write_index if raw_priority is None else int(raw_priority)
        clamp = _coerce_optional_clamp(raw_write.get("clamp"))
        telemetry_label = str(raw_write.get("telemetry_label") or _transition_rule_telemetry_label(rule_id, raw_write)).strip()
        effect_raw = raw_write.get("effect")
        effect = None if effect_raw is None else str(effect_raw).strip()
    else:
        raise TypeError(f"VTC transition rule '{rule_id}' write entry must be a WriteSpec or mapping")

    if not variable_id:
        raise ValueError(f"VTC transition rule '{rule_id}' write requires variable_id")
    if not expression:
        raise ValueError(f"VTC transition rule '{rule_id}' write to '{variable_id}' requires expression")
    if condition == "":
        raise ValueError(f"VTC transition rule '{rule_id}' write to '{variable_id}' condition must be non-empty when provided")
    if composition not in RULE_WRITE_COMPOSITIONS:
        raise ValueError(
            f"VTC transition rule '{rule_id}' write to '{variable_id}' composition '{composition}' is not one of "
            f"{', '.join(RULE_WRITE_COMPOSITIONS)}"
        )
    if not phase:
        raise ValueError(f"VTC transition rule '{rule_id}' write to '{variable_id}' requires phase")
    if priority < 0:
        raise ValueError(f"VTC transition rule '{rule_id}' write to '{variable_id}' priority must be non-negative")
    if not telemetry_label:
        raise ValueError(f"VTC transition rule '{rule_id}' write to '{variable_id}' requires telemetry_label")
    if effect == "":
        raise ValueError(f"VTC transition rule '{rule_id}' write to '{variable_id}' effect must be non-empty when provided")

    return {
        "variable_id": variable_id,
        "expression": expression,
        "condition": condition,
        "composition": composition,
        "phase": phase,
        "priority": priority,
        "clamp": clamp,
        "telemetry_label": telemetry_label,
        "effect": effect,
    }


def _coerce_optional_clamp(raw_clamp: Any) -> tuple[float, float] | None:
    if raw_clamp is None:
        return None
    clamp_values = list(raw_clamp)
    if len(clamp_values) != 2:
        raise ValueError("VTC transition rule clamp must contain exactly two values")
    low = float(clamp_values[0])
    high = float(clamp_values[1])
    if low > high:
        raise ValueError("VTC transition rule clamp lower bound must be <= upper bound")
    return (low, high)


def _transition_rule_telemetry_label(rule_id: str, write: Mapping[str, Any]) -> str:
    """``rule_id:effect``, or ``rule_id:variable_id`` for an unlabelled write. The id names the rule."""
    effect = write.get("effect")
    variable_id = write.get("variable_id", "unknown")
    suffix = effect if effect is not None else variable_id
    return f"{rule_id}:{suffix}"


def _combine_checked_predicates(rule: Expr | None, write: Expr | None) -> ASTNode | None:
    if rule is None:
        return None if write is None else write.ast
    if write is None:
        return rule.ast
    return BinaryOp(op=OperatorType.AND, left=rule.ast, right=write.ast)


def _combined_condition(rule_condition: str | None, write_condition: str | None) -> str | None:
    if rule_condition is None:
        return write_condition
    if write_condition is None:
        return rule_condition
    return f"({rule_condition}) and ({write_condition})"


def compile_vtc_action_writes(
    actions: Sequence[VTCActionWriteSource],
    targets: Mapping[str, VTCWriteTarget],
) -> VTCActionWriteProgram:
    """Compile ActionConfig writes into VTC records sorted by phase, priority, and action id."""
    return compile_vtc_action_writes_with_phase_graph(actions, targets, TransitionPhaseGraph.default())


def compile_vtc_action_writes_with_phase_graph(
    actions: Sequence[VTCActionWriteSource],
    targets: Mapping[str, VTCWriteTarget],
    phase_graph: TransitionPhaseGraph,
) -> VTCActionWriteProgram:
    """Compile ActionConfig writes using an explicit VTC transition phase graph."""
    return _compile_vtc_action_writes_with_phase_graph(actions, targets, phase_graph, affordance_index_by_name=None, checked=None)


def compile_vtc_affordance_occupancy(
    actions: Sequence[VTCActionWriteSource],
    targets: Mapping[str, VTCWriteTarget],
    affordance_ids: Sequence[str],
) -> VTCActionWriteProgram:
    """Compile affordance occupancy action writes with source-affordance row targeting."""
    return compile_vtc_affordance_occupancy_with_phase_graph(actions, targets, affordance_ids, TransitionPhaseGraph.default())


def compile_vtc_affordance_occupancy_with_phase_graph(
    actions: Sequence[VTCActionWriteSource],
    targets: Mapping[str, VTCWriteTarget],
    affordance_ids: Sequence[str],
    phase_graph: TransitionPhaseGraph,
) -> VTCActionWriteProgram:
    """Compile affordance occupancy writes using an explicit VTC transition phase graph."""
    return lower_vtc_affordance_occupancy(actions, targets, affordance_ids, phase_graph, None)


def lower_vtc_affordance_occupancy(
    actions: Sequence[VTCActionWriteSource],
    targets: Mapping[str, VTCWriteTarget],
    affordance_ids: Sequence[str],
    phase_graph: TransitionPhaseGraph,
    checked: Mapping[str, Expr] | None,
) -> VTCActionWriteProgram:
    affordance_index_by_name = _affordance_index_by_name(affordance_ids)
    return _compile_vtc_action_writes_with_phase_graph(
        actions, targets, phase_graph, affordance_index_by_name=affordance_index_by_name, checked=checked
    )


ACTION_WRITE_AGENT_AXIS_SCOPES: frozenset[VariableScope] = frozenset({VariableScope.AGENT})
"""Scopes an action write may target: an action write lands on the acting agent's row.

A global also has one row per world, and under S1 the acting agent's world is its row,
but admitting action writes to world state is an authoring decision of its own; a
global is written by a transition rule or an interaction effect."""

BATCH_AXIS_SCOPES: frozenset[VariableScope] = frozenset({VariableScope.GLOBAL, VariableScope.AGENT, VariableScope.AFFORDANCE})
"""Scopes whose registry storage leads with the batch axis: one row per agent, or per world.

Under S1 (2026-10-25) the batch is independent single-agent worlds, so the world axis
of a global or an affordance variable and the agent axis coincide at runtime; a
transition rule's target row in any of them is masked by its own agent's (world's)
activity. The authoring contract still tells them apart: a global reads as a scalar in
its world, an affordance variable as one row per affordance (`townlet.vfs.namespace`)."""

AFFORDANCE_OCCUPANCY_PHASE = "resolve_affordance_access_and_occupancy"
METER_BOUNDS_PHASE = "clamp_and_validate"
"""The phase at which every meter is clamped to its declared bounds (``compile_vtc_bounds_clamps``).

A transition rule may write a meter at this phase or any earlier one; later, the write would
escape the bounds, so the compiler refuses it."""
AFFORDANCE_OCCUPANCY_COMPOSITIONS = frozenset({"claim_if_free", "capacity_claim"})


_AGENT_ROW_SHAPES = frozenset({"scalar", "agent"})
"""Value shapes an action write's expression and condition may produce.

An action write lands per acting agent, so its value is one per agent (or a
scalar): an agent row or an occupancy claimant's payload."""


def _rule_reads(namespace: Namespace, *asts: ASTNode | None) -> tuple[str, ...]:
    """The storage names of every variable and meter the ASTs read, sorted: a rule's reads are derived, never authored (S8).

    Runs after the spelling check and the type check, so every path the ASTs read
    resolves through the one resolver; ``agent_id`` is an engine name, no state.
    """
    paths = frozenset().union(*(read_paths(ast) for ast in asts if ast is not None))
    symbols = (namespace.resolve(path, TRANSITION_WRITE) for path in paths)
    return tuple(sorted({symbol.name for symbol in symbols if symbol.stored}))


_RULE_ADMITTED_SHAPES: dict[VariableScope, frozenset[str]] = {
    VariableScope.GLOBAL: frozenset({"scalar"}),
    VariableScope.AGENT: _AGENT_ROW_SHAPES,
    VariableScope.AFFORDANCE: frozenset({"scalar", "affordance"}),
}
"""Value shapes a transition-rule write (expression and condition) may produce, by target scope."""


def _action_write_scope_refusal(
    write: WriteSpec,
    action_name: str,
    target_scope: VariableScope,
    affordance_index: int | None,
) -> str | None:
    """Why an action write cannot apply to its target's declared scope, or None when it can.

    An action write applies per acting agent. Its target must therefore have one row
    per agent (an agent-axis scope or a meter bar), except for an affordance occupancy
    claim, which writes the acting action's source-affordance row of an
    affordance-scoped variable.
    """
    prefix = f"Action '{action_name}' write '{write.telemetry_label}' targets"
    if target_scope == VariableScope.AFFORDANCE:
        is_claim = (
            write.composition in AFFORDANCE_OCCUPANCY_COMPOSITIONS
            and write.phase == AFFORDANCE_OCCUPANCY_PHASE
            and affordance_index is not None
        )
        if is_claim:
            return None
        return (
            f"{prefix} variable '{write.variable_id}', declared scope 'affordance'. An action writes affordance-scoped "
            f"state only as an occupancy claim: composition {' or '.join(sorted(AFFORDANCE_OCCUPANCY_COMPOSITIONS))} "
            f"at phase '{AFFORDANCE_OCCUPANCY_PHASE}', from an action that declares source_affordance."
        )
    if write.composition in AFFORDANCE_OCCUPANCY_COMPOSITIONS:
        return (
            f"{prefix} variable '{write.variable_id}', declared scope '{target_scope.value}', with composition "
            f"'{write.composition}'. An occupancy claim writes its action's source-affordance row of an "
            "affordance-scoped variable; declare the claimed state with scope affordance."
        )
    if target_scope in ACTION_WRITE_AGENT_AXIS_SCOPES:
        return None
    admitted = ", ".join(sorted(scope.value for scope in ACTION_WRITE_AGENT_AXIS_SCOPES))
    return (
        f"{prefix} variable '{write.variable_id}', declared scope '{target_scope.value}'. An action write applies to "
        f"the acting agent's row, so its target must be a meter bar or a variable of scope {admitted}. "
        f"A '{target_scope.value}' variable is written by a transition rule or an interaction effect."
    )


def _compile_vtc_action_writes_with_phase_graph(
    actions: Sequence[VTCActionWriteSource],
    targets: Mapping[str, VTCWriteTarget],
    phase_graph: TransitionPhaseGraph,
    *,
    affordance_index_by_name: Mapping[str, int] | None,
    checked: Mapping[str, Expr] | None,
) -> VTCActionWriteProgram:
    namespace = _write_namespace(targets)
    sources = _expression_sources_of(targets)
    schema = namespace.schema(TRANSITION_WRITE)
    compiled_writes: list[CompiledVTCActionWrite] = []
    refusals: list[VTCWriteRefusal] = []
    admitted = phase_graph.action_phases

    for action in actions:
        source_affordance = _action_source_affordance(action)
        affordance_index = _action_affordance_index(source_affordance, affordance_index_by_name, action.name)
        for write_index, raw_write in enumerate(action.writes):
            write = _coerce_write_spec(raw_write, action.name)
            origin_key = f"actions:{action.name}:writes[{write_index}]"
            if write.phase not in admitted:
                if write.phase in phase_graph.ordered_phases:
                    reason = f"phase '{write.phase}', which runs without the tick's actions, so the write could never apply"
                else:
                    reason = _unknown_phase_reason(write.phase)
                refusals.append(
                    VTCWriteRefusal(
                        origin_key=origin_key,
                        kind="phase",
                        message=(
                            f"Action '{action.name}' write '{write.telemetry_label}' is scheduled at {reason}. "
                            f"Action writes are admitted at: {', '.join(admitted)}"
                        ),
                    )
                )
                continue
            prefix = f"Action '{action.name}' write '{write.telemetry_label}'"
            target_name, target_refusal = _resolve_write_target(write.variable_id, namespace, prefix)
            if target_refusal is not None:
                refusals.append(VTCWriteRefusal(origin_key=origin_key, kind="scope", message=target_refusal))
                continue
            assert target_name is not None
            target = targets[target_name]
            scope_refusal = _action_write_scope_refusal(write, action.name, target.scope, affordance_index)
            if scope_refusal is not None:
                refusals.append(VTCWriteRefusal(origin_key=origin_key, kind="scope", message=scope_refusal))
                continue
            try:
                expression_expr = _check_write_expression(
                    write.expression, f"{origin_key}.expression", namespace, checked, TRANSITION_WRITE
                )
                condition_expr = None
                if write.condition is not None:
                    condition_expr = _check_write_expression(
                        write.condition, f"{origin_key}.condition", namespace, checked, TRANSITION_WRITE
                    )
            except TypeCheckError as exc:
                refusals.append(VTCWriteRefusal(origin_key=origin_key, kind="type", message=f"{prefix}: {exc}"))
                continue
            type_refusal = _write_type_refusal(
                schema,
                checked_expression=expression_expr,
                expression=write.expression,
                condition_type=None if condition_expr is None else condition_expr.type,
                condition=write.condition,
                target_id=write.variable_id,
                target_type=target.type,
                composition=write.composition,
                clamp=write.clamp,
                prefix=f"Action '{action.name}' write '{write.telemetry_label}'",
            )
            if type_refusal is not None:
                refusals.append(VTCWriteRefusal(origin_key=origin_key, kind="type", message=type_refusal))
                continue
            # From here on the ASTs are the inlined ones: what the write evaluates (S4).
            inlined = _inline_write_reads(
                sources,
                expression=expression_expr,
                expression_text=write.expression,
                predicates=() if condition_expr is None else (condition_expr,),
                condition_text=write.condition,
                origin_key=origin_key,
                prefix=prefix,
            )
            if isinstance(inlined, VTCWriteRefusal):
                refusals.append(inlined)
                continue
            expression_ast, condition_ast = inlined
            payload_refusal = _element_payload_refusal(
                expression_ast=expression_ast,
                expression=write.expression,
                target_id=write.variable_id,
                target_type=target.type,
                composition=write.composition,
                prefix=prefix,
            )
            if payload_refusal is not None:
                refusals.append(VTCWriteRefusal(origin_key=origin_key, kind="type", message=payload_refusal))
                continue
            # A shape refusal is the second half of the type proof (payload, then axes),
            # so it reports under the same kind.
            shape_refusal = _write_shape_refusal(
                expression_expr=expression_expr,
                expression=write.expression,
                predicates=() if condition_expr is None else (condition_expr,),
                condition=write.condition,
                admitted_expression=_AGENT_ROW_SHAPES,
                admitted_condition=_AGENT_ROW_SHAPES,
                target_id=write.variable_id,
                target_scope=target.scope,
                prefix=f"Action '{action.name}' write '{write.telemetry_label}'",
            )
            if shape_refusal is not None:
                refusals.append(VTCWriteRefusal(origin_key=origin_key, kind="type", message=shape_refusal))
                continue
            compiled_writes.append(
                CompiledVTCActionWrite(
                    action_id=action.id,
                    action_name=action.name,
                    source_affordance=source_affordance,
                    affordance_index=affordance_index,
                    variable_id=target_name,
                    target_scope=target.scope,
                    expression=write.expression,
                    expression_ast=expression_ast,
                    condition=write.condition,
                    condition_ast=condition_ast,
                    composition=write.composition,
                    phase=write.phase,
                    priority=write.priority,
                    clamp=write.clamp,
                    telemetry_label=write.telemetry_label,
                    draw_site=_draw_site(f"action:{action.name}:{write_index}", expression_ast, condition_ast),
                    authored_expression=expression_expr,
                    authored_condition_ast=None if condition_expr is None else condition_expr.ast,
                )
            )

    if refusals:
        raise VTCWriteRefusalError(tuple(refusals))
    # For each action, the stable sort preserves the authored write index on ties.
    return VTCActionWriteProgram(
        writes=tuple(sorted(compiled_writes, key=lambda item: (phase_graph.sort_key(item.phase), item.priority, item.action_id))),
        symbols=namespace.entries(TRANSITION_WRITE),
    )


def _affordance_index_by_name(affordance_ids: Sequence[str]) -> dict[str, int]:
    index_by_name: dict[str, int] = {}
    for index, raw_name in enumerate(affordance_ids):
        name = str(raw_name)
        if not name:
            raise ValueError("VTC affordance occupancy compiler received an empty affordance id")
        if name in index_by_name:
            raise ValueError(f"Duplicate affordance id '{name}' in VTC affordance occupancy compiler")
        index_by_name[name] = index
    return index_by_name


def _action_source_affordance(action: VTCActionWriteSource) -> str | None:
    source_affordance = action.source_affordance
    if source_affordance is None:
        return None
    return str(source_affordance)


def _action_affordance_index(
    source_affordance: str | None,
    affordance_index_by_name: Mapping[str, int] | None,
    action_name: str,
) -> int | None:
    if affordance_index_by_name is None or source_affordance is None:
        return None
    try:
        return affordance_index_by_name[source_affordance]
    except KeyError as exc:
        raise ValueError(f"Action '{action_name}' references unknown source_affordance '{source_affordance}'") from exc


def _coerce_write_spec(write: WriteSpec | Mapping[str, Any], action_name: str) -> WriteSpec:
    if isinstance(write, WriteSpec):
        return write
    if isinstance(write, Mapping):
        return WriteSpec.model_validate(dict(write))
    raise TypeError(f"Action '{action_name}' write entry must be a WriteSpec or mapping")


def compile_vtc_threshold_cascades(
    cascades: Sequence[VTCThresholdCascadeSource | Mapping[str, Any]],
    meters: Sequence[VTCPassiveDepletionSource | Mapping[str, Any]],
) -> VTCThresholdCascadeProgram:
    """Compile bars.yaml cascades into VTC threshold-delta transition rules."""
    return compile_vtc_threshold_cascades_with_phase_graph(cascades, meters, TransitionPhaseGraph.default())


def compile_vtc_threshold_cascades_with_phase_graph(
    cascades: Sequence[VTCThresholdCascadeSource | Mapping[str, Any]],
    meters: Sequence[VTCPassiveDepletionSource | Mapping[str, Any]],
    phase_graph: TransitionPhaseGraph,
) -> VTCThresholdCascadeProgram:
    """Compile bars.yaml cascades using an explicit VTC transition phase graph.

    ``meters`` supplies the declared bounds of each cascade's *target*: a cascade
    writes the target meter, so the target's ceiling is the one that applies.
    """
    compiled_rules: list[CompiledVTCThresholdCascade] = []
    bounds_by_meter: dict[str, tuple[float, float]] = {}
    for raw_meter in meters:
        if isinstance(raw_meter, Mapping):
            meter_name = str(raw_meter["name"])
            meter_bounds = raw_meter["bounds"]
        else:
            meter_name = raw_meter.name
            meter_bounds = raw_meter.bounds
        bounds_by_meter[meter_name] = _coerce_meter_bounds(meter_bounds)

    for priority, raw_cascade in enumerate(cascades):
        cascade = _coerce_threshold_cascade(raw_cascade)
        threshold_literal = _format_rule_float(cascade["threshold"])
        strength_literal = _format_rule_float(-cascade["strength"])
        condition = f"bar.{cascade['source']} < {threshold_literal}"
        expression = (
            "0.0"
            if cascade["threshold"] == 0.0
            else f"{strength_literal} * (({threshold_literal} - bar.{cascade['source']}) / {threshold_literal})"
        )
        source_ast = _meter_read(cascade["source"])
        threshold_ast = _generated_float(cascade["threshold"])
        delta_ast: ASTNode = Constant(0.0)
        if cascade["threshold"] != 0.0:
            fraction = BinaryOp(BinaryOp(threshold_ast, OperatorType.SUB, source_ast), OperatorType.DIV, threshold_ast)
            delta_ast = BinaryOp(_generated_float(-cascade["strength"]), OperatorType.MUL, fraction)
        rule_id = cascade["rule_id"]
        target_bounds = bounds_by_meter.get(cascade["target"])
        if target_bounds is None:
            raise ValueError(
                "Threshold cascade targets a meter with no declared bounds.\n"
                f"  Cascade: {rule_id}\n"
                f"  Target meter: {cascade['target']}\n"
                f"  Meters supplied: {sorted(bounds_by_meter)}\n"
                "  Rule: a cascade writes its target, so the target must declare bounds.min/bounds.max."
            )
        compiled_rules.append(
            CompiledVTCThresholdCascade(
                rule_id=rule_id,
                kind="threshold_delta",
                source_variable_id=cascade["source"],
                variable_id=cascade["target"],
                expression=expression,
                expression_ast=delta_ast,
                condition=condition,
                condition_ast=BinaryOp(source_ast, OperatorType.LT, threshold_ast),
                composition="additive_delta",
                phase="after_tick",
                priority=priority,
                clamp=target_bounds,
                telemetry_label=f"threshold_delta:{rule_id}",
                cascade_threshold=cascade["threshold"],
                cascade_strength=cascade["strength"],
            )
        )

    return VTCThresholdCascadeProgram(
        rules=tuple(
            sorted(
                compiled_rules,
                key=lambda item: (phase_graph.sort_key(item.phase), item.priority, item.rule_id),
            )
        )
    )


def _coerce_threshold_cascade(cascade: VTCThresholdCascadeSource | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(cascade, Mapping):
        source = str(cascade["source"])
        target = str(cascade["target"])
        threshold = float(cascade["threshold"])
        strength = float(cascade["strength"])
        rule_id = str(cascade.get("id") or cascade.get("rule_id") or f"{source}->{target}")
    else:
        source = cascade.source
        target = cascade.target
        threshold = float(cascade.threshold)
        strength = float(cascade.strength)
        rule_id = str(getattr(cascade, "id", None) or f"{source}->{target}")

    return {
        "rule_id": rule_id,
        "source": source,
        "target": target,
        "threshold": threshold,
        "strength": strength,
    }


def compile_vtc_bounds_clamps_with_phase_graph(
    meters: Sequence[VTCPassiveDepletionSource | Mapping[str, Any]],
    phase_graph: TransitionPhaseGraph,
) -> VTCBoundsClampProgram:
    """Compile declared meter bounds using an explicit VTC transition phase graph."""
    compiled_rules: list[CompiledVTCBoundsClamp] = []

    for priority, raw_meter in enumerate(meters):
        meter = _coerce_bounds_clamp(raw_meter)
        low_literal = _format_rule_float(meter["bounds_min"])
        high_literal = _format_rule_float(meter["bounds_max"])
        expression = f"clamp(bar.{meter['name']}, {low_literal}, {high_literal})"
        compiled_rules.append(
            CompiledVTCBoundsClamp(
                rule_id=f"bounds:{meter['name']}",
                kind="bounds_clamp",
                source_variable_id=meter["name"],
                variable_id=meter["name"],
                expression=expression,
                expression_ast=FunctionCall(
                    "clamp",
                    (_meter_read(meter["name"]), _generated_float(meter["bounds_min"]), _generated_float(meter["bounds_max"])),
                ),
                condition=None,
                condition_ast=None,
                composition="overwrite",
                phase=METER_BOUNDS_PHASE,
                priority=priority,
                clamp=(meter["bounds_min"], meter["bounds_max"]),
                telemetry_label=f"bounds_clamp:{meter['name']}",
            )
        )

    return VTCBoundsClampProgram(
        rules=tuple(
            sorted(
                compiled_rules,
                key=lambda item: (phase_graph.sort_key(item.phase), item.priority, item.rule_id),
            )
        )
    )


def _coerce_bounds_clamp(meter: VTCPassiveDepletionSource | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(meter, Mapping):
        name = str(meter["name"])
        bounds = meter["bounds"]
    else:
        name = meter.name
        bounds = meter.bounds

    bounds_min, bounds_max = _coerce_meter_bounds(bounds)
    return {
        "name": name,
        "bounds_min": bounds_min,
        "bounds_max": bounds_max,
    }


def compile_vtc_passive_depletions(meters: Sequence[VTCPassiveDepletionSource | Mapping[str, Any]]) -> VTCPassiveDepletionProgram:
    """Compile meter passive depletion rates into VTC overwrite rules."""
    return compile_vtc_passive_depletions_with_phase_graph(meters, TransitionPhaseGraph.default())


def compile_vtc_passive_depletions_with_phase_graph(
    meters: Sequence[VTCPassiveDepletionSource | Mapping[str, Any]],
    phase_graph: TransitionPhaseGraph,
) -> VTCPassiveDepletionProgram:
    """Compile meter passive depletion rates using an explicit VTC transition phase graph."""
    compiled_rules: list[CompiledVTCPassiveDepletion] = []

    for priority, raw_meter in enumerate(meters):
        meter = _coerce_passive_depletion(raw_meter)
        depletion_literal = _format_rule_float(meter["passive"])
        expression = f"bar.{meter['name']} - {depletion_literal}"
        expression += f" + {_format_rule_float(meter['natural'])}"
        compiled_rules.append(
            CompiledVTCPassiveDepletion(
                rule_id=f"passive:{meter['name']}",
                kind="passive_depletion",
                source_variable_id=meter["name"],
                variable_id=meter["name"],
                expression=expression,
                expression_ast=BinaryOp(
                    BinaryOp(_meter_read(meter["name"]), OperatorType.SUB, _generated_float(meter["passive"])),
                    OperatorType.ADD,
                    _generated_float(meter["natural"]),
                ),
                condition=None,
                condition_ast=None,
                composition="overwrite",
                phase="tick",
                priority=priority,
                clamp=(meter["bounds_min"], meter["bounds_max"]),
                telemetry_label=f"passive_depletion:{meter['name']}",
                passive_rate=meter["passive"],
                recovery_rate=meter["natural"],
            )
        )

    return VTCPassiveDepletionProgram(
        rules=tuple(
            sorted(
                compiled_rules,
                key=lambda item: (phase_graph.sort_key(item.phase), item.priority, item.rule_id),
            )
        )
    )


def _coerce_meter_bounds(bounds: Any) -> tuple[float, float]:
    """Read the declared [min, max] off a bar's bounds, mapping or attribute form.

    Shared by the passive-depletion and threshold-cascade coercions so the declared
    ceiling is read one way in both. `_coerce_terminal_condition_meter` deliberately
    does NOT use it: it needs `lethal_min`/`lethal_max` as well, which a 2-tuple
    cannot carry.
    """
    if isinstance(bounds, Mapping):
        return float(bounds["min"]), float(bounds["max"])
    return float(bounds.min), float(bounds.max)


def _coerce_passive_depletion(meter: VTCPassiveDepletionSource | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(meter, Mapping):
        name = str(meter["name"])
        recovery = meter["recovery"]
        natural = float(recovery["natural"] if isinstance(recovery, Mapping) else recovery.natural)
        depletion = meter["depletion"]
        passive = float(depletion["passive"] if isinstance(depletion, Mapping) else getattr(depletion, "passive"))
        bounds = meter["bounds"]
    else:
        name = meter.name
        natural = float(meter.recovery.natural)
        passive = float(meter.depletion.passive)
        bounds = meter.bounds

    bounds_min, bounds_max = _coerce_meter_bounds(bounds)
    return {
        "name": name,
        "passive": passive,
        "natural": natural,
        "bounds_min": bounds_min,
        "bounds_max": bounds_max,
    }


def compile_vtc_modulations(modulations: Sequence[VTCModulationSource | Mapping[str, Any]]) -> VTCModulationProgram:
    """Compile affordance modulation parameters into VTC multiplier rules."""
    return compile_vtc_modulations_with_phase_graph(modulations, TransitionPhaseGraph.default())


def compile_vtc_modulations_with_phase_graph(
    modulations: Sequence[VTCModulationSource | Mapping[str, Any]],
    phase_graph: TransitionPhaseGraph,
) -> VTCModulationProgram:
    """Compile affordance modulation parameters using an explicit VTC transition phase graph."""
    compiled_rules: list[CompiledVTCModulation] = []

    for raw_modulation in modulations:
        modulation = _coerce_modulation(raw_modulation)
        for affordance in modulation["affordances"]:
            threshold_literal = _format_rule_float(modulation["threshold"])
            min_multiplier_literal = _format_rule_float(modulation["min_multiplier"])
            one = Constant(1.0)
            expression_ast: ASTNode = one
            if modulation["threshold"] == 0.0:
                expression = "1.0"
            else:
                expression = (
                    f"where(bar.{modulation['bar']} < {threshold_literal}, "
                    f"{min_multiplier_literal} + (1.0 - {min_multiplier_literal}) * "
                    f"(bar.{modulation['bar']} / {threshold_literal}), 1.0)"
                )
                source_ast = _meter_read(modulation["bar"])
                threshold_ast = _generated_float(modulation["threshold"])
                min_ast = _generated_float(modulation["min_multiplier"])
                ratio = BinaryOp(source_ast, OperatorType.DIV, threshold_ast)
                slope = BinaryOp(one, OperatorType.SUB, min_ast)
                affine = BinaryOp(min_ast, OperatorType.ADD, BinaryOp(slope, OperatorType.MUL, ratio))
                expression_ast = FunctionCall("where", (BinaryOp(source_ast, OperatorType.LT, threshold_ast), affine, one))
            rule_id = f"{modulation['bar']}->{affordance}"
            compiled_rules.append(
                CompiledVTCModulation(
                    rule_id=rule_id,
                    kind="modulation",
                    source_variable_id=modulation["bar"],
                    target_affordance_id=affordance,
                    variable_id=f"affordance.{affordance}.multiplier",
                    expression=expression,
                    expression_ast=expression_ast,
                    condition=None,
                    condition_ast=None,
                    composition="multiplicative_modifier",
                    # Not runner-dispatched: the affordance engine reads these multipliers
                    # while it applies affordance effects, so they belong to that phase.
                    phase="after_interactions",
                    priority=len(compiled_rules),
                    # B3: this clamp bounds an affordance EFFECTIVENESS MULTIPLIER, not a
                    # meter. [0, 1] is the multiplier's own domain and has nothing to do
                    # with bars.*.bounds — do not "harmonise" it onto the declared meter
                    # bounds the way WS-1(e) did for the passive/cascade/runtime clamps.
                    clamp=(0.0, 1.0),
                    telemetry_label=f"modulation:{rule_id}",
                    modulation_threshold=modulation["threshold"],
                    min_multiplier=modulation["min_multiplier"],
                )
            )

    return VTCModulationProgram(
        rules=tuple(
            sorted(
                compiled_rules,
                key=lambda item: (phase_graph.sort_key(item.phase), item.priority, item.rule_id),
            )
        )
    )


def _coerce_modulation(modulation: VTCModulationSource | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(modulation, Mapping):
        bar = str(modulation["bar"])
        affordances = [str(affordance) for affordance in modulation["affordances"]]
        modulation_type = str(modulation["type"])
        threshold = float(modulation["threshold"])
        min_multiplier = float(modulation["min_multiplier"])
    else:
        bar = modulation.bar
        affordances = [str(affordance) for affordance in modulation.affordances]
        modulation_type = str(modulation.type)
        threshold = float(modulation.threshold)
        min_multiplier = float(modulation.min_multiplier)

    if modulation_type != "linear_multiplier":
        raise ValueError(
            f"Unsupported VTC modulation type '{modulation_type}' for bar '{bar}': the one modulation type is "
            "'linear_multiplier' (an affordance's effect scales linearly from min_multiplier at bar value 0.0 up to "
            "1.0 at threshold). Declare type: linear_multiplier."
        )

    return {
        "bar": bar,
        "affordances": affordances,
        "threshold": threshold,
        "min_multiplier": min_multiplier,
    }


def compile_vtc_interaction_progress(
    affordances: Sequence[VTCInteractionProgressSource | Mapping[str, Any]],
) -> VTCInteractionProgressProgram:
    """Compile multi-tick affordance durations into VTC progress and completion rules."""
    return compile_vtc_interaction_progress_with_phase_graph(affordances, TransitionPhaseGraph.default())


def compile_vtc_interaction_progress_with_phase_graph(
    affordances: Sequence[VTCInteractionProgressSource | Mapping[str, Any]],
    phase_graph: TransitionPhaseGraph,
) -> VTCInteractionProgressProgram:
    """Compile multi-tick affordance durations using an explicit VTC transition phase graph."""
    progress_rules: list[CompiledVTCInteractionProgress] = []
    completion_bonus_rules: list[CompiledVTCInteractionCompletionBonus] = []
    progress_expression = "where(same_affordance and affordance_is_open and chosen_interact, interaction_progress + 1, 0)"
    progress = Variable("interaction_progress")
    active = BinaryOp(
        BinaryOp(Variable("same_affordance"), OperatorType.AND, Variable("affordance_is_open")),
        OperatorType.AND,
        Variable("chosen_interact"),
    )
    progress_ast = FunctionCall("where", (active, BinaryOp(progress, OperatorType.ADD, Constant(1)), Constant(0)))

    for raw_affordance in affordances:
        affordance = _coerce_interaction_progress_affordance(raw_affordance)
        if affordance["interaction_type"] not in PROGRESS_INTERACTION_TYPES:
            continue

        name = affordance["name"]
        duration_ticks = affordance["duration_ticks"]
        priority = len(progress_rules)
        slug = _rule_slug(name)
        progress_rules.append(
            CompiledVTCInteractionProgress(
                rule_id=f"{slug}_advance_interaction_progress",
                kind="interaction_progress",
                source_variable_id="interaction_progress",
                target_affordance_id=name,
                variable_id="interaction_progress",
                expression=progress_expression,
                expression_ast=progress_ast,
                condition=None,
                condition_ast=None,
                composition="overwrite",
                phase="advance_interaction_progress",
                priority=priority,
                clamp=None,
                telemetry_label=f"interaction_progress:{name}",
                duration_ticks=duration_ticks,
            )
        )

        completion_expression = f"interaction_progress >= {duration_ticks}"
        completion_bonus_rules.append(
            CompiledVTCInteractionCompletionBonus(
                rule_id=f"{slug}_completion_bonus",
                kind="interaction_completion_bonus",
                source_variable_id="interaction_progress",
                target_affordance_id=name,
                variable_id=f"affordance.{name}.completed",
                expression=completion_expression,
                expression_ast=BinaryOp(progress, OperatorType.GTE, Constant(duration_ticks)),
                condition=None,
                condition_ast=None,
                composition="event",
                phase="after_completions",
                priority=priority,
                clamp=None,
                telemetry_label=f"interaction_completion_bonus:{name}",
                duration_ticks=duration_ticks,
            )
        )

    return VTCInteractionProgressProgram(
        progress_rules=tuple(
            sorted(
                progress_rules,
                key=lambda item: (phase_graph.sort_key(item.phase), item.priority, item.rule_id),
            )
        ),
        completion_bonus_rules=tuple(
            sorted(
                completion_bonus_rules,
                key=lambda item: (phase_graph.sort_key(item.phase), item.priority, item.rule_id),
            )
        ),
    )


def _coerce_interaction_progress_affordance(
    affordance: VTCInteractionProgressSource | Mapping[str, Any],
) -> dict[str, Any]:
    if isinstance(affordance, Mapping):
        name = str(affordance["name"])
        interaction_type = str(affordance["interaction_type"])
        duration_ticks = affordance.get("duration_ticks")
    else:
        name = affordance.name
        interaction_type = str(affordance.interaction_type)
        duration_ticks = affordance.duration_ticks

    if interaction_type not in INTERACTION_TYPES:
        raise ValueError(
            f"Unsupported VTC interaction_type '{interaction_type}' for affordance '{name}' — "
            f"the closed vocabulary is {sorted(INTERACTION_TYPES)} (townlet.config.interaction_type)"
        )
    if interaction_type in PROGRESS_INTERACTION_TYPES:
        if duration_ticks is None:
            raise ValueError(
                f"Affordance '{name}' interaction_type='{interaction_type}' requires duration_ticks: a progress "
                f"interaction ({', '.join(sorted(PROGRESS_INTERACTION_TYPES))}) runs over several ticks. Declare "
                f"duration_ticks: <positive integer>, or use an interaction type without progress "
                f"({', '.join(sorted(INTERACTION_TYPES - PROGRESS_INTERACTION_TYPES))})."
            )
        duration = int(duration_ticks)
        if duration <= 0:
            raise ValueError(
                f"Affordance '{name}' duration_ticks must be a positive integer (the ticks the interaction runs), got "
                f"{duration}. For an interaction that completes at once, use an interaction type without progress "
                f"({', '.join(sorted(INTERACTION_TYPES - PROGRESS_INTERACTION_TYPES))})."
            )
    else:
        duration = None

    return {
        "name": name,
        "interaction_type": interaction_type,
        "duration_ticks": duration,
    }


def compile_vtc_affordance_gates(affordances: Sequence[VTCAffordanceGateSource | Mapping[str, Any]]) -> VTCAffordanceGateProgram:
    """Compile affordance opening hours into VTC action-legality gate rules."""
    return compile_vtc_affordance_gates_with_phase_graph(affordances, TransitionPhaseGraph.default())


def compile_vtc_affordance_gates_with_phase_graph(
    affordances: Sequence[VTCAffordanceGateSource | Mapping[str, Any]],
    phase_graph: TransitionPhaseGraph,
) -> VTCAffordanceGateProgram:
    """Compile affordance opening hours using an explicit VTC transition phase graph."""
    compiled_rules: list[CompiledVTCAffordanceGate] = []

    for priority, raw_affordance in enumerate(affordances):
        affordance = _coerce_affordance_gate(raw_affordance)
        expression = _opening_hours_expression(affordance["windows"])
        name = affordance["name"]
        compiled_rules.append(
            CompiledVTCAffordanceGate(
                rule_id=f"{_rule_slug(name)}_open_window",
                kind="affordance_gate",
                source_variable_id="time_of_day",
                target_affordance_id=name,
                variable_id=f"opening_hours:{name}",
                expression=expression,
                expression_ast=_opening_hours_ast(affordance["windows"]),
                condition=None,
                condition_ast=None,
                composition="overwrite",
                phase="before_movement",
                priority=priority,
                clamp=None,
                telemetry_label=f"affordance_gate:{name}",
            )
        )

    return VTCAffordanceGateProgram(
        rules=tuple(
            sorted(
                compiled_rules,
                key=lambda item: (phase_graph.sort_key(item.phase), item.priority, item.rule_id),
            )
        )
    )


def _coerce_affordance_gate(affordance: VTCAffordanceGateSource | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(affordance, Mapping):
        name = str(affordance["name"])
        opening_hours = affordance["opening_hours"]
    else:
        name = affordance.name
        opening_hours = affordance.opening_hours

    enabled = _opening_hours_enabled(opening_hours)
    if not enabled:
        return {"name": name, "windows": [(0.0, 24.0)]}

    windows = _opening_hours_windows(opening_hours)
    if not windows:
        raise ValueError(f"Affordance '{name}' opening_hours.enabled=true requires at least one VTC gate window")
    return {"name": name, "windows": windows}


def _opening_hours_enabled(opening_hours: Any) -> bool:
    if isinstance(opening_hours, Mapping):
        return bool(opening_hours["enabled"])
    return bool(opening_hours.enabled)


def _opening_hours_windows(opening_hours: Any) -> list[tuple[float, float]]:
    schedule = opening_hours["schedule"] if isinstance(opening_hours, Mapping) else opening_hours.schedule
    windows: list[tuple[float, float]] = []
    for window in schedule:
        if isinstance(window, Mapping):
            start = window["start"]
            end = window["end"]
        else:
            start = window.start
            end = window.end
        windows.append((float(start), float(end)))
    return windows


def _opening_hours_expression(windows: Sequence[tuple[float, float]]) -> str:
    expressions = [
        f"time_in_window(temporal.time_of_day, {_format_rule_float(start)}, {_format_rule_float(end)})" for start, end in windows
    ]
    return " or ".join(expressions)


def _opening_hours_ast(windows: Sequence[tuple[float, float]]) -> ASTNode:
    clock = PathAccess(("temporal", "time_of_day"))
    nodes = (FunctionCall("time_in_window", (clock, _generated_float(start), _generated_float(end))) for start, end in windows)
    result: ASTNode = next(nodes)
    for node in nodes:
        result = BinaryOp(result, OperatorType.OR, node)
    return result


def _config_field(config: Any, field: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        return config.get(field, default)
    return getattr(config, field, default)


def _iter_config_items(value: Any) -> list[Any]:
    if value is None:
        return []
    return list(value)


def _rule_slug(name: str) -> str:
    return "".join(char.lower() if char.isalnum() else "_" for char in name).strip("_") or "affordance"


def _required_clamp(clamp: tuple[float, float] | None, telemetry_label: str) -> tuple[float, float]:
    if clamp is None:
        raise ValueError(f"Generated VTC rule '{telemetry_label}' requires explicit clamp bounds for scripted execution")
    return clamp


def _format_rule_float(value: float) -> str:
    return repr(float(value))
