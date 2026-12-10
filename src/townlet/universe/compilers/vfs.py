"""VFS-domain compiler boundary."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from townlet.config.items_config import ItemsAppearanceConfig
from townlet.config.variables_config import VariableDeclaration, VariablesConfig
from townlet.universe.compiled import CompiledVFSProfiles
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError, CompilationMessage
from townlet.universe.source_map import SourceMap, locate
from townlet.vfs.namespace import ExpressionSource, SpellingError, inline_expression_reads
from townlet.vfs.profiles import VFSProfileCompiler
from townlet.vfs.schema import VariableDef, VariableScope
from townlet.world.expression.checked import Expr

_ENGINE_TICK_ID = "tick"


class _SpawnPredicateRefusedError(Exception):
    """One spawn predicate the runtime could not evaluate; the message says why."""


_DETERMINISTIC_TENSOR_INITIALIZERS = frozenset({"zeros", "ones", "eye"})


def _literal_tensor_default(mode: str, shape: list[int], *, var_id: str) -> list[Any]:
    """Lower one deterministic tensor initializer to its exact row-major literal."""
    if mode == "eye":
        if len(shape) != 2 or shape[0] != shape[1]:
            raise ValueError(f"Exposed VFS variable '{var_id}' initial_value_mode 'eye' requires a square 2D shape; got {shape}")
        return [[1.0 if row == column else 0.0 for column in range(shape[1])] for row in range(shape[0])]

    fill = 0.0 if mode == "zeros" else 1.0

    def filled(axis: int) -> list[Any]:
        if axis == len(shape) - 1:
            return [fill for _ in range(shape[axis])]
        return [filled(axis + 1) for _ in range(shape[axis])]

    return filled(0)


#: What a row the level declares but neither deploys nor names in the mapping holds: padding.
#: Its affordance is never placed, its commands never run and its token is absent. A bounded
#: variable's padding is this value held to its bounds, so every row starts inside them.
UNDEPLOYED_AFFORDANCE_ROW = 0.0


def per_affordance_rows(
    var_id: str,
    initial: Mapping[str, float],
    *,
    affordances: Sequence[str],
    deployed: Collection[str],
    bounds: tuple[float, float] | None,
) -> list[float]:
    """Lower a per-affordance initial value onto one level's affordance slots, in slot order.

    The compiler's semantic check has already refused a deployed affordance with no key."""
    padding = UNDEPLOYED_AFFORDANCE_ROW
    if bounds is not None:
        padding = min(max(UNDEPLOYED_AFFORDANCE_ROW, bounds[0]), bounds[1])
    rows: list[float] = []
    for name in affordances:
        if name in initial:
            rows.append(float(initial[name]))
        elif name in deployed:
            raise ValueError(f"Variable '{var_id}' names no initial value for deployed affordance '{name}'")
        else:
            rows.append(padding)
    return rows


def _engine_tick_variable_def() -> VariableDef:
    return VariableDef(
        id=_ENGINE_TICK_ID,
        scope=VariableScope.GLOBAL,
        type="scalar",
        default=0.0,
        lifetime="episode",
        readable_by=["agent", "engine"],
        writable_by=["engine"],
        # float32 storage is integer-exact to 2^24; persistent-lifetime counters are
        # hamlet-0268336cd1's question, not this variable's contract.
        bounds=None,
        computed=False,
        description="Engine-written step counter — the one temporal primitive (token-obs design ruling 6).",
    )


class VFSCompiler:
    """Compile VFS profiles, schemas, and spawn predicates."""

    def compile_profiles(
        self,
        config: VariablesConfig,
        checked: Mapping[str, Expr],
    ) -> CompiledVFSProfiles:
        """Lower one canonical roster into internal expression and item products."""
        compiler = VFSProfileCompiler()
        bound = {
            var.id: checked[f"variables:declarations[{index}].expression"]
            for index, var in enumerate(config.declarations)
            if var.expression is not None
        }
        globals_ = config.for_scope(VariableScope.GLOBAL)
        agents = config.for_scope(VariableScope.AGENT)
        # Each scope compiles against the other's roster: agent expressions read globals
        # by bare name (the runtime evaluates the global profile first); global
        # expressions refuse agent ids as scope widening.
        return CompiledVFSProfiles(
            global_profile=(compiler.lower_profile(globals_, bound) if globals_ else None),
            agent_profile=(compiler.lower_profile(agents, bound) if agents else None),
            item_profiles={name: compiler.compile_item_profile(name, config.for_item_profile(name)) for name in config.item_profiles},
        )

    def build_runtime_variables(
        self, config: VariablesConfig, *, meters: Sequence[str], affordances: Sequence[str], deployed: Collection[str]
    ) -> tuple[VariableDef, ...]:
        """Lower each authored registry variable exactly once, in declaration order, with its declared static access policy.

        Declaration order is semantic: it orders the agent state roster (every stored agent scalar,
        ``agent_state_roster``). ``meters`` are the level's meter ids (``resolve_meters``); a meter is
        published by the ``meter`` token, not as a ``variable_element``, so its compiled definition
        carries no exposure. ``affordances`` is the level's affordance roster in slot order and
        ``deployed`` the ones it deploys: a per-affordance initial value lowers onto the level's own rows."""
        meter_ids = frozenset(meters)
        return (
            _engine_tick_variable_def(),
            *(
                self._variable_to_definition(
                    variable, affordances=affordances, deployed=deployed, exposed_to=() if variable.id in meter_ids else variable.exposed_to
                )
                for variable in config.declarations
                if variable.scope != VariableScope.ITEM
            ),
        )

    def _variable_to_definition(
        self, variable: VariableDeclaration, *, affordances: Sequence[str], deployed: Collection[str], exposed_to: Sequence[str]
    ) -> VariableDef:
        """One declaration as a validated runtime definition; ``exposed_to`` is the exposure it is lowered with."""
        mode = variable.initial_value_mode
        params = variable.initial_value_params
        default = variable.initial_value
        if isinstance(default, dict):
            default = per_affordance_rows(variable.id, default, affordances=affordances, deployed=deployed, bounds=variable.bounds)
        if exposed_to and mode in _DETERMINISTIC_TENSOR_INITIALIZERS:
            assert variable.shape is not None
            default = _literal_tensor_default(mode, variable.shape, var_id=variable.id)
            mode, params = None, None
        return VariableDef(
            id=variable.id,
            scope=variable.scope,
            type=variable.type,
            lifetime=variable.lifetime,
            readable_by=list(variable.readable_by),
            writable_by=list(variable.writable_by),
            default=default,
            shape=variable.shape,
            dims=variable.dims,
            initial_value_mode=mode,
            initial_value_params=params,
            normalization=variable.normalization,
            exposed_to=list(exposed_to),
            semantic_type=variable.semantic_type,
            bounds=variable.bounds,
            computed=variable.expression is not None,
            description=variable.description,
        )

    def derive_evaluation_marks(self, config: VariablesConfig) -> dict[str, set[str]]:
        """Expressions are state; evaluate them irrespective of observation exposure."""
        return {
            scope.value: {variable.id for variable in config.for_scope(scope) if variable.expression is not None}
            for scope in (VariableScope.GLOBAL, VariableScope.AGENT)
            if any(variable.expression is not None for variable in config.for_scope(scope))
        }


def compile_item_spawn_conditions(
    appearance: ItemsAppearanceConfig,
    *,
    checked: Mapping[str, Expr],
    expressions: Mapping[str, ExpressionSource],
    source_map: SourceMap | None,
    level_name: str,
) -> ItemsAppearanceConfig:
    """Return spawn rules with checked predicate ASTs, leaving the declaration untouched.

    Resolution has already checked that this context serves every read and that
    the result is boolean. Inline pure expression reads because spawns run after
    tick state resets, when a stored expression value could be stale. Refuse
    non-inlinable expression reads at the rule's authored location.
    """
    declaration = f"levels/{level_name}/items_appearance"
    issues: list[CompilationMessage] = []
    compiled_rules = []
    for index, rule in enumerate(appearance.items):
        key = f"{declaration}:items[{index}].when"
        try:
            ast = None
            if rule.when is not None:
                ast = inline_expression_reads(checked[key].ast, expressions, consumer="an item spawn", enclosing_depth=0)
            compiled_rules.append(rule.model_copy(update={"when_ast": ast}))
        except SpellingError as refusal:
            issues.append(
                CompilationMessage(
                    code=ErrorCode.ITEM_SPAWN_CONDITION,
                    message=f"Spawn condition for item '{rule.item_type}': {rule.when!r} {refusal}",
                    location=locate(source_map, key, declaration),
                )
            )
    if issues:
        raise CompilationError("Item spawn conditions", issues)
    return appearance.model_copy(update={"items": compiled_rules})
