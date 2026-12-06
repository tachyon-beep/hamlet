"""VFS profile compilation with expression evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import networkx as nx  # type: ignore[import-untyped]

from townlet.config.variables_config import VariableDeclaration
from townlet.vfs.access_policy import validate_static_access
from townlet.vfs.history import same_instant_refs
from townlet.vfs.namespace import AGENT_EXPRESSION, GLOBAL_EXPRESSION, Namespace, profile_read_context
from townlet.vfs.schema import NormalizationSpec, VariableScope
from townlet.world.expression import ASTNode, PathAccess, Variable
from townlet.world.expression.ast_nodes import BinaryOp, Constant, FunctionCall, IfThenElse, UnaryOp
from townlet.world.expression.checked import Expr, Origin, check_expr
from townlet.world.expression.functions import FUNCTION_SPECS, SHAPE_AGENT_ROWS, SHAPE_DRAW, SHAPE_POINTWISE
from townlet.world.expression.type_checker import TypeCheckError

__all__ = [
    "VFSProfileCompiler",
    "CircularDependencyError",
    "CompiledVariable",
    "CompiledGlobalProfile",
    "CompiledItemProfile",
    "VariableExpressionError",
]


@dataclass
class CompiledVariable:
    """Compiled VFS variable with parsed expression."""

    name: str
    type: str
    exposed_to: tuple[str, ...] = field(metadata={"identity_unordered": True})
    lifetime: str
    readable_by: tuple[str, ...] = field(metadata={"identity_unordered": True})
    writable_by: tuple[str, ...] = field(metadata={"identity_unordered": True})
    expression: str | None = field(default=None, metadata={"identity": False})
    ast: ASTNode | None = None  # None if initial_value
    initial_value: int | float | bool | list | None = None
    result_type: str | None = None  # Inferred type from type checker
    shape: list[int] | None = None
    initial_value_mode: str | None = None
    initial_value_params: dict | None = None
    dims: int | None = None
    # The author's declared observation group, retained for every compiled scope.
    semantic_type: str | None = None
    # The declared normalization — REQUIRED at exposure, absent when unexposed
    # (token-obs spec §2, normalization authority; hamlet-b8ad2ffcd6).
    normalization: NormalizationSpec | None = None

    def __post_init__(self) -> None:
        validate_static_access(self.name, self.readable_by, self.writable_by, self.exposed_to)
        self.readable_by = tuple(self.readable_by)
        self.writable_by = tuple(self.writable_by)
        self.exposed_to = tuple(self.exposed_to)


@dataclass
class CompiledGlobalProfile:
    """Compiled global VFS profile."""

    variables: list[CompiledVariable]
    dependencies: dict[str, tuple[str, ...]]  # In-profile dependencies per variable


@dataclass(frozen=True)
class CompiledItemProfile:
    """Compiled item VFS profile with variables in topological order."""

    profile_name: str  # Profile name (e.g., "food_stats")
    variables: list[CompiledVariable] = field(metadata={"identity_unordered": True})  # Runtime uses dependency order.

    def __post_init__(self):
        # Make variables tuple for immutability
        if not isinstance(self.variables, tuple):
            object.__setattr__(self, "variables", tuple(self.variables))


class CircularDependencyError(Exception):
    """Raised when circular dependency detected in VFS variables; ``variable_id`` is one variable on the cycle."""

    def __init__(self, variable_id: str, message: str) -> None:
        super().__init__(message)
        self.variable_id = variable_id


class VariableExpressionError(TypeCheckError):
    """A variable's expression is refused; ``variable_id`` locates the refusal at its declaration."""

    def __init__(self, variable_id: str, message: str) -> None:
        super().__init__(message)
        self.variable_id = variable_id


class VFSProfileCompiler:
    """Compiles VFS profiles with expression dependency resolution."""

    def build_dependency_graph(self, variables: Sequence[VariableDeclaration]) -> nx.DiGraph:
        return self._dependency_graph(variables, self._check_profile(variables, {}, ()))

    def _dependency_graph(self, variables: Sequence[VariableDeclaration], checked: Mapping[str, Expr]) -> nx.DiGraph:
        """Build the same-instant dependency graph of one profile (edges dependency -> dependent).

        An edge is a read of another in-profile variable's value at the current instant.
        A ``lag(x, n)`` read is not one: it reads ``x``'s history ring, committed after
        every variable evaluates (``vfs.history.same_instant_refs``). So a self-reference
        or a cycle closed only through ``lag`` sorts, and any other cycle refuses.
        The engine clock ``tick`` is an input, never an edge.
        """
        graph: nx.DiGraph = nx.DiGraph()
        graph.add_nodes_from(var.id for var in variables)
        # Edges are added in declaration order, never set order, so the sort and any reported cycle are the
        # same under every process hash seed.
        declared = [v.id for v in variables]
        for var in variables:
            if var.expression is None:
                continue
            reads = same_instant_refs(checked[var.id].ast)
            for dep in declared:
                if dep in reads:
                    graph.add_edge(dep, var.id)
        return graph

    def topological_sort(self, variables: Sequence[VariableDeclaration]) -> list[VariableDeclaration]:
        """Sort variables in dependency order.

        Returns list of variables sorted topologically.
        Raises CircularDependencyError if dependency cycles exist.
        """
        sorted_vars, _ = self.topological_sort_with_dependencies(variables)
        return sorted_vars

    def topological_sort_with_dependencies(
        self, variables: Sequence[VariableDeclaration]
    ) -> tuple[list[VariableDeclaration], dict[str, tuple[str, ...]]]:
        """Return both sorted variables and dependency map."""
        return self._topological_sort_internal(variables, self._check_profile(variables, {}, ()))

    def _topological_sort_internal(
        self, variables: Sequence[VariableDeclaration], checked: Mapping[str, Expr]
    ) -> tuple[list[VariableDeclaration], dict[str, tuple[str, ...]]]:
        graph = self._dependency_graph(variables, checked)

        # Check for cycles
        try:
            # networkx raises NetworkXUnfeasible if cycles exist
            sorted_names = list(nx.topological_sort(graph))
        except nx.NetworkXUnfeasible:
            # Find a cycle for error message
            order = {v.id: index for index, v in enumerate(variables)}
            cycle = next(iter(nx.simple_cycles(graph)))
            start = min(range(len(cycle)), key=lambda index: order[cycle[index]])
            cycle = cycle[start:] + cycle[:start]
            cycle_str = " -> ".join([*cycle, cycle[0]])
            raise CircularDependencyError(
                cycle[0],
                f"Circular dependency detected in cycle: {cycle_str}. Each variable in it reads another's value at the "
                "same instant; only a lag(x, n) read (the value n ticks ago) may close a cycle or a self-reference.",
            )

        # Map names back to variable configs
        name_to_var = {v.id: v for v in variables}
        sorted_vars = [name_to_var[name] for name in sorted_names]

        dependencies: dict[str, tuple[str, ...]] = {}
        for name in sorted_names:
            deps = tuple(sorted(graph.predecessors(name)))
            dependencies[name] = deps

        return sorted_vars, dependencies

    def compile_variable(
        self,
        var: VariableDeclaration,
        schema: dict[str, str],
    ) -> CompiledVariable:
        """Check a standalone declaration against its explicitly supplied schema."""
        context = profile_read_context(var.scope)
        namespace = Namespace(
            variables=[(name, VariableScope.GLOBAL, kind) for name, kind in schema.items() if "." not in name],
            meters=[name.removeprefix("bar.") for name in schema if name.startswith("bar.")],
            item_profiles={},
        )
        expr = None
        if var.expression is not None:
            expr = check_expr(var.expression, Origin.synthetic("<variable>", var.id), context, namespace)
        return self._lower_variable(var, expr)

    def _lower_variable(self, var: VariableDeclaration, expr: Expr | None) -> CompiledVariable:
        # Variable with a static init source (no expression). The DTO enforces at least one of
        # {initial_value, initial_value_mode, expression}; initial_value_mode is how tensor
        # variables initialize (zeros/ones/eye/random_*). An expression variable may ALSO
        # declare initial_value (PDR-0143) — handled in the expression branch below, which is
        # why this branch is keyed on the absence of an expression, not the presence of a value.
        if var.expression is None:
            return CompiledVariable(
                name=var.id,
                exposed_to=tuple(var.exposed_to),
                lifetime=var.lifetime,
                readable_by=tuple(var.readable_by),
                writable_by=tuple(var.writable_by),
                type="float" if var.type == "scalar" else var.type,
                expression=None,
                ast=None,
                initial_value=var.initial_value,
                result_type="float" if var.type == "scalar" else var.type,
                shape=var.shape,
                initial_value_mode=var.initial_value_mode,
                initial_value_params=var.initial_value_params,
                dims=var.dims,
                semantic_type=var.semantic_type,
                normalization=var.normalization,
            )

        assert expr is not None
        ast, result_type = expr.ast, expr.type

        # Verify result type matches declared type
        if result_type != var.type and not (var.type == "scalar" and result_type in {"int", "float"}):
            raise TypeCheckError(f"Variable '{var.id}' declared as {var.type} but expression returns {result_type}")

        return CompiledVariable(
            name=var.id,
            exposed_to=tuple(var.exposed_to),
            lifetime=var.lifetime,
            readable_by=tuple(var.readable_by),
            writable_by=tuple(var.writable_by),
            type="float" if var.type == "scalar" else var.type,
            expression=var.expression,
            ast=ast,
            initial_value=var.initial_value,
            result_type=result_type,
            shape=var.shape,
            initial_value_mode=var.initial_value_mode,
            initial_value_params=var.initial_value_params,
            dims=var.dims,
            semantic_type=var.semantic_type,
            normalization=var.normalization,
        )

    def compile_profile(
        self,
        variables: Sequence[VariableDeclaration],
        bar_schema: dict[str, str] | None = None,
        *,
        cross_scope: Sequence[VariableDeclaration],
    ) -> CompiledGlobalProfile:
        """Check and lower a standalone profile."""
        return self.lower_profile(variables, bar_schema or {}, cross_scope, self._check_profile(variables, bar_schema or {}, cross_scope))

    @staticmethod
    def _check_profile(
        variables: Sequence[VariableDeclaration], bars: Mapping[str, str], cross_scope: Sequence[VariableDeclaration]
    ) -> dict[str, Expr]:
        namespace = Namespace(
            variables=[(var.id, var.scope, var.type) for var in (*variables, *cross_scope)],
            meters=bars,
            item_profiles={},
        )
        checked = {}
        for var in variables:
            if var.expression is None:
                continue
            context = profile_read_context(var.scope)
            try:
                checked[var.id] = check_expr(var.expression, Origin.synthetic("<variables>", var.id), context, namespace)
            except TypeCheckError as exc:
                raise VariableExpressionError(var.id, str(exc)) from exc
        return checked

    def lower_profile(
        self,
        variables: Sequence[VariableDeclaration],
        bar_schema: Mapping[str, str],
        cross_scope: Sequence[VariableDeclaration],
        checked: Mapping[str, Expr],
    ) -> CompiledGlobalProfile:
        """Lower a checked global or agent expression group."""
        scopes = {var.scope for var in variables}
        if len(scopes) != 1:
            raise ValueError(f"A profile compiles one registry scope at a time; got {sorted(str(scope) for scope in scopes)}")
        (scope,) = scopes
        if scope not in {VariableScope.GLOBAL, VariableScope.AGENT}:
            raise ValueError(f"Variable expression execution supports global and agent scopes only; got {scope}")
        other_scope = VariableScope.AGENT if scope == VariableScope.GLOBAL else VariableScope.GLOBAL
        stray_scopes = {var.scope for var in cross_scope} - {other_scope}
        if stray_scopes:
            raise ValueError(
                f"cross_scope for a {scope} profile holds {other_scope} declarations only; got {sorted(str(s) for s in stray_scopes)}"
            )

        sorted_vars, dependencies = self._topological_sort_internal(variables, checked)

        # The one resolver (VFS round-2 S5): the namespace of this profile's scope. An
        # agent expression reads every global by bare name (the runtime evaluates the
        # global profile first and feeds the agent profile the registry state, so these
        # are inputs, not dependency edges: build_dependency_graph only links
        # same-profile ids). Every profile variable enters up front with its declared
        # type and scope shape; a same-instant read is still ordered by the sort above,
        # a lag read may name a variable later in the order, or the variable itself.
        namespace = Namespace(
            variables=[(var.id, var.scope, var.type) for var in (*variables, *cross_scope)],
            meters=bar_schema or {},
            item_profiles={},
        )
        context = AGENT_EXPRESSION if scope == VariableScope.AGENT else GLOBAL_EXPRESSION
        shapes = namespace.shapes(context)
        compiled_vars = []

        for var in sorted_vars:
            try:
                compiled_vars.append(self._compile_profile_variable(var, shapes, checked.get(var.id)))
            except VariableExpressionError:
                raise
            except TypeCheckError as exc:
                raise VariableExpressionError(var.id, str(exc)) from exc

        return CompiledGlobalProfile(variables=compiled_vars, dependencies=dependencies)

    def _compile_profile_variable(
        self,
        var: VariableDeclaration,
        shapes: dict[str, str],
        expr: Expr | None,
    ) -> CompiledVariable:
        """Prove that a checked expression fits its variable's scope and storage."""
        compiled = self._lower_variable(var, expr)
        if compiled.ast is not None:
            if var.type not in {"scalar", "bool"}:
                raise TypeCheckError(
                    f"Variable '{var.id}' declares type '{var.type}' with an expression, but an expression variable is "
                    "scalar or bool: a vector or tensor variable takes initial_value / initial_value_mode and is written "
                    "by action writes, rules or effects. Read a vector through a function that consumes it "
                    "(distance, within_radius, gather) in a scalar or bool expression variable."
                )
            expected_shape = "agent" if var.scope == VariableScope.AGENT else "scalar"
            try:
                output_shape = self._shape(compiled.ast, shapes, draw_axis=expected_shape)
            except TypeCheckError as exc:
                raise TypeCheckError(f"Variable '{var.id}' expression '{var.expression}': {exc}") from exc
            if output_shape != expected_shape:
                raise TypeCheckError(self._scope_shape_refusal(var, output_shape))
        return compiled

    @staticmethod
    def _scope_shape_refusal(var: VariableDeclaration, output_shape: str) -> str:
        """Why an expression's row shape does not fit its declared scope, and what to declare instead."""
        if var.scope == VariableScope.AGENT:
            return (
                f"Variable '{var.id}' is agent-scope but its expression '{var.expression}' reads no per-agent state: "
                f"its shape is {output_shape}, one value per world. Declare '{var.id}' with scope: global, or read "
                "agent state (an agent variable, a meter 'bar.<m>', a position function) so it varies per agent."
            )
        return (
            f"Variable '{var.id}' is global-scope but its expression '{var.expression}' is {output_shape}-shaped, "
            f"one value per agent (it reads agent state or calls a position function). Declare '{var.id}' with "
            "scope: agent, or read global state only."
        )

    @classmethod
    def expression_shape(cls, node: ASTNode, shapes: dict[str, str]) -> str:
        """Prove the output shape of an action write's or transition rule's expression.

        A draw there is one per world row (``draw_axis`` ``scalar``), which every target
        scope admits: per agent on an agent target (S1: one agent per world), spread along
        the affordance rows of an affordance target.
        """
        return cls._shape(node, shapes, draw_axis="scalar")

    @classmethod
    def _shape(cls, node: ASTNode, shapes: dict[str, str], *, draw_axis: str) -> str:
        """Prove the leading registry axes of an expression's value without evaluating it.

        A shape names the leading registry axes of a value: ``scalar`` (one value per
        world, no further axis), ``agent`` (one row per agent) or ``affordance`` (one row
        per affordance). ``scalar`` joins with anything; two distinct axes refuse, because
        the evaluator aligns trailing dimensions and would combine them by coincidence
        of extents. Batch size stays symbolic throughout.

        A call's shape comes from its registry spec (``FunctionSpec.shape``), never from
        a list kept here: ``SHAPE_POINTWISE`` joins the arguments' axes (a vector
        argument contributes its scope's axis; the payload is the type checker's);
        ``SHAPE_AGENT_ROWS`` is one row per agent; ``SHAPE_DRAW`` joins the arguments'
        axes with ``draw_axis``, the row axis of the context the expression runs in, so
        a literal-only draw is still one draw per row. Whether a context carries what a
        call needs (history, positions, a random stream) is ``Namespace.refusals``'s
        question, answered before this runs.
        """
        if isinstance(node, Constant):
            return "scalar"
        if isinstance(node, Variable):
            if node.name not in shapes:
                raise TypeCheckError(
                    f"'{node.name}' is no variable, meter or engine name this context reads; declare it in the pack's "
                    "variables declaration, or spell a meter 'bar.<name>'"
                )
            return shapes[node.name]
        if isinstance(node, PathAccess):
            path = ".".join(node.segments)
            if path not in shapes:
                raise TypeCheckError(f"'{path}' is no meter or item state this context reads; a meter is 'bar.<name>'")
            return shapes[path]
        if isinstance(node, UnaryOp):
            return cls._shape(node.operand, shapes, draw_axis=draw_axis)
        if isinstance(node, BinaryOp):
            return cls._join([node.left, node.right], shapes, draw_axis, extra=None)
        if isinstance(node, IfThenElse):
            return cls._join([node.condition, node.true_branch, node.false_branch], shapes, draw_axis, extra=None)
        if isinstance(node, FunctionCall):
            spec = FUNCTION_SPECS.get(node.function_name)
            if spec is None:
                raise TypeCheckError(f"'{node.function_name}' is not a registered expression function")
            if spec.shape == SHAPE_POINTWISE:
                return cls._join(list(node.arguments), shapes, draw_axis, extra=None)
            if spec.shape == SHAPE_AGENT_ROWS:
                return cls._join(list(node.arguments), shapes, draw_axis, extra="agent")
            assert spec.shape == SHAPE_DRAW, spec
            return cls._join(list(node.arguments), shapes, draw_axis, extra=draw_axis)
        raise TypeCheckError(
            f"a {type(node).__name__} has no row shape in a variable expression, action write or transition rule; "
            "read one element of a vector with gather(vector, index)"
        )

    @classmethod
    def _join(cls, operands: Sequence[ASTNode], shapes: dict[str, str], draw_axis: str, *, extra: str | None) -> str:
        """The one axis ``operands`` (and ``extra``) share, ``scalar`` joining with anything."""
        axes = {cls._shape(operand, shapes, draw_axis=draw_axis) for operand in operands}
        if extra is not None:
            axes.add(extra)
        axes.discard("scalar")
        if not axes:
            return "scalar"
        if len(axes) == 1:
            (axis,) = axes
            return axis
        raise TypeCheckError(
            f"it combines values of different shapes {sorted(axes)}; their axes do not align, so the result "
            "would depend on coincidences of extent"
        )

    def compile_item_profile(
        self,
        profile_name: str,
        variables: Sequence[VariableDeclaration],
        bar_schema: dict[str, str],
    ) -> CompiledItemProfile:
        """Compile item VFS profile.

        Args:
            profile_name: Named item schema from the variables declaration
            bar_schema: Type schema for bars (for expression type checking)

        Returns:
            Compiled item profile with variables in topological order

        Raises:
            ValueError: If circular dependencies detected
        """
        for item_var in variables:
            if item_var.expression is not None:
                raise ValueError(
                    f"Item-profile variable '{item_var.id}' declares an expression, but item-profile "
                    "expressions have no evaluator (hamlet-bc0a5deeff) — nothing would ever run it. "
                    "Declare initial_value and drive the variable via effects, or wait for the "
                    "evaluation build. Refusing loudly beats silent inertness."
                )

        # Sort variables in dependency order
        sorted_vars, _ = self._topological_sort_internal(variables, {})

        # Compile each variable
        compiled_vars: list[CompiledVariable] = []

        for var in sorted_vars:
            compiled = self._lower_variable(var, None)
            if var.type in {"agent_ref", "item_ref", "affordance_ref", "effect_ref"} and var.initial_value is None:
                compiled.initial_value = -1
            compiled_vars.append(compiled)

        return CompiledItemProfile(
            profile_name=profile_name,
            variables=compiled_vars,
        )
