"""VFS profile compilation with expression evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import networkx as nx  # type: ignore[import-untyped]

from townlet.config.variables_config import VariableDeclaration
from townlet.vfs.access_policy import validate_static_access
from townlet.vfs.history import same_instant_refs
from townlet.vfs.namespace import Namespace, profile_read_context, reduction_suggestion
from townlet.vfs.schema import NormalizationSpec, VariableScope
from townlet.world.expression import ASTNode
from townlet.world.expression.checked import Expr, Origin, check_expr
from townlet.world.expression.functions import EVERY_REQUIREMENT, REQUIRES_RANDOM, unserved_requirement
from townlet.world.expression.type_checker import TypeCheckError

__all__ = [
    "VFSProfileCompiler",
    "CircularDependencyError",
    "CompiledVariable",
    "CompiledGlobalProfile",
    "CompiledItemProfile",
    "VariableExpressionError",
]


_SERVED_WITHOUT_STREAMS = EVERY_REQUIREMENT - {REQUIRES_RANDOM}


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
    # Only exposed variables carry a semantic type in their observation descriptor.
    semantic_type: str | None = None
    # The declared normalization — REQUIRED at exposure, absent when unexposed
    # (token-obs spec §2, normalization authority).
    normalization: NormalizationSpec | None = None
    # The declared inclusive (low, high) bounds of a numeric scalar, or None: the engine
    # clamps a bounded variable to them and ``fraction()`` scales by them.
    bounds: tuple[float, float] | None = field(kw_only=True)

    @property
    def sample_site(self) -> str | None:
        """The variable's own draw site. Reading another variable's saved result adds no site."""
        if self.ast is None or unserved_requirement(self.ast, _SERVED_WITHOUT_STREAMS) is None:
            return None
        return f"var:{self.name}"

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
        return self._dependency_graph(variables, self._check_profile(variables, ()))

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
        return self._topological_sort_internal(variables, self._check_profile(variables, ()))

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
            variables=[(name, VariableScope.GLOBAL, kind, ()) for name, kind in schema.items() if "." not in name],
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
        # declare initial_value — handled in the expression branch below, which is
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
                bounds=var.bounds,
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
            bounds=var.bounds,
        )

    def compile_profile(
        self,
        variables: Sequence[VariableDeclaration],
        *,
        cross_scope: Sequence[VariableDeclaration],
    ) -> CompiledGlobalProfile:
        """Check and lower a standalone profile."""
        return self.lower_profile(variables, self._check_profile(variables, cross_scope))

    @staticmethod
    def _check_profile(variables: Sequence[VariableDeclaration], cross_scope: Sequence[VariableDeclaration]) -> dict[str, Expr]:
        if variables:
            scope = variables[0].scope
            other_scope = VariableScope.AGENT if scope == VariableScope.GLOBAL else VariableScope.GLOBAL
            stray = {var.scope for var in cross_scope} - {other_scope}
            if stray:
                raise ValueError(
                    f"cross_scope for a {scope} profile holds {other_scope} declarations only; got {sorted(str(v) for v in stray)}"
                )
        namespace = Namespace.of_registry((*variables, *cross_scope), item_profiles={})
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
        checked: Mapping[str, Expr],
    ) -> CompiledGlobalProfile:
        """Lower a checked global or agent expression group."""
        scopes = {var.scope for var in variables}
        if len(scopes) != 1:
            raise ValueError(f"A profile compiles one registry scope at a time; got {sorted(str(scope) for scope in scopes)}")
        (scope,) = scopes
        if scope not in {VariableScope.GLOBAL, VariableScope.AGENT}:
            raise ValueError(f"Variable expression execution supports global and agent scopes only; got {scope}")
        sorted_vars, dependencies = self._topological_sort_internal(variables, checked)

        compiled_vars = []

        for var in sorted_vars:
            try:
                compiled_vars.append(self._compile_profile_variable(var, checked.get(var.id)))
            except VariableExpressionError:
                raise
            except TypeCheckError as exc:
                raise VariableExpressionError(var.id, str(exc)) from exc

        return CompiledGlobalProfile(variables=compiled_vars, dependencies=dependencies)

    def _compile_profile_variable(
        self,
        var: VariableDeclaration,
        expr: Expr | None,
    ) -> CompiledVariable:
        """Prove that a checked expression fits its variable's scope and storage."""
        compiled = self._lower_variable(var, expr)
        if compiled.ast is not None:
            if var.type not in {"scalar", "int", "bool"}:
                raise TypeCheckError(
                    f"Variable '{var.id}' declares type '{var.type}' with an expression, but an expression variable is "
                    "scalar, int or bool. A vector or tensor variable takes initial_value / initial_value_mode and is written "
                    "by action writes, rules or effects. Read a vector through a function that consumes it "
                    "(distance, within_radius, gather) in a scalar, int or bool expression variable."
                )
            expected_shape = "agent" if var.scope == VariableScope.AGENT else "scalar"
            assert expr is not None
            if expr.rows != expected_shape:
                raise TypeCheckError(self._scope_shape_refusal(var, expr))
        return compiled

    @staticmethod
    def _scope_shape_refusal(var: VariableDeclaration, expr: Expr) -> str:
        """Why an expression's row shape does not fit its declared scope, and what to declare instead."""
        output_shape = expr.rows
        if var.scope == VariableScope.AGENT:
            return (
                f"Variable '{var.id}' is agent-scope but its expression '{var.expression}' reads no per-agent state: "
                f"its shape is {output_shape}, one value per world. Move '{var.id}' to variables.declarations, or read "
                "agent state (an agent variable, a position function) so it varies per agent."
            )
        reduce = ""
        if output_shape == "agent":
            reduce = reduction_suggestion(str(var.expression), expr.type)
        return (
            f"Variable '{var.id}' is global-scope but its expression '{var.expression}' is {output_shape}-shaped, "
            f"one value per agent (it reads agent state or calls a position function). Move '{var.id}' to the "
            f"agent group's members, or read global state only.{reduce}"
        )

    def compile_item_profile(
        self,
        profile_name: str,
        variables: Sequence[VariableDeclaration],
    ) -> CompiledItemProfile:
        """Compile item VFS profile.

        Args:
            profile_name: Name of the item group that declares these members

        Returns:
            Compiled item profile with variables in topological order

        Raises:
            ValueError: If circular dependencies detected
        """
        for item_var in variables:
            if item_var.expression is not None:
                raise ValueError(
                    f"Item group '{profile_name}' member '{item_var.id}' declares an expression. "
                    "Only world and agent variables evaluate expressions. Set expression: null, "
                    "declare initial_value and update the member through effects."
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
