"""VFS-domain compiler boundary."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from townlet.config.bars_v2_config import BarsV2Config, MeterConfig
from townlet.config.environment_config import EnvironmentConfig as EnvConfigV21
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
#: Its affordance is never placed, its commands never run and its token is absent.
UNDEPLOYED_AFFORDANCE_ROW = 0.0


def per_affordance_rows(var_id: str, initial: Mapping[str, float], *, affordances: Sequence[str], deployed: Collection[str]) -> list[float]:
    """Lower a per-affordance initial value onto one level's affordance slots, in slot order.

    The compiler's semantic check has already refused a deployed affordance with no key."""
    rows: list[float] = []
    for name in affordances:
        if name in initial:
            rows.append(float(initial[name]))
        elif name in deployed:
            raise ValueError(f"Variable '{var_id}' names no initial value for deployed affordance '{name}'")
        else:
            rows.append(UNDEPLOYED_AFFORDANCE_ROW)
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
        description="Engine-written step counter — the one temporal primitive (token-obs design ruling 6).",
    )


def meter_variable_def(meter: MeterConfig) -> VariableDef:
    """One ``bars`` meter as registry state: an agent scalar carrying its declared bounds.

    Its initial value is the bar's, re-initialised by every episode reset. It is not exposed
    as a variable (the ``meter`` token carries it) and is still spelled ``bar.<name>``.
    """
    return VariableDef(
        id=meter.name,
        scope=VariableScope.AGENT,
        type="scalar",
        default=float(meter.initial),
        lifetime="episode",
        readable_by=["agent", "engine"],
        writable_by=["engine"],
        exposed_to=[],
        bounds=(float(meter.bounds.min), float(meter.bounds.max)),
        description=None,
    )


class VFSCompiler:
    """Compile VFS profiles, schemas, and spawn predicates."""

    def compile_profiles(
        self,
        config: VariablesConfig,
        bar_schema: dict[str, str],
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
            item_profiles={
                name: compiler.compile_item_profile(name, config.for_item_profile(name), bar_schema) for name in config.item_profiles
            },
        )

    @staticmethod
    def meters_in_index_order(environment: EnvConfigV21, bars: BarsV2Config) -> tuple[MeterConfig, ...]:
        """The level's meters in the compiled meter index order (the environment vocabulary's order).

        Stage 3 refuses any disagreement between the two vocabularies, so every name has a bar.
        """
        by_name = {meter.name: meter for meter in bars.meters}
        return tuple(by_name[meter.name] for meter in environment.environment.meters)

    def build_runtime_variables(
        self, config: VariablesConfig, *, meters: Sequence[MeterConfig], affordances: Sequence[str], deployed: Collection[str]
    ) -> tuple[VariableDef, ...]:
        """Lower each authored registry variable exactly once, with its declared static access policy.

        ``meters`` are the level's ``bars`` meters in compiled meter-index order
        (``meters_in_index_order``): each is registered as a bounded agent scalar, in that order,
        ahead of the authored variables (``meter_variable_def``), so the agent state roster is the
        meter index every positional consumer reads.
        ``affordances`` is the level's affordance roster in slot order and ``deployed`` the ones
        it deploys: a per-affordance initial value lowers onto the level's own rows."""
        return (
            _engine_tick_variable_def(),
            *(meter_variable_def(meter) for meter in meters),
            *(
                self._variable_to_definition(variable, affordances=affordances, deployed=deployed)
                for variable in config.declarations
                if variable.scope != VariableScope.ITEM
            ),
        )

    def _variable_to_definition(
        self, variable: VariableDeclaration, *, affordances: Sequence[str], deployed: Collection[str]
    ) -> VariableDef:
        mode = variable.initial_value_mode
        params = variable.initial_value_params
        default = variable.initial_value
        if isinstance(default, dict):
            default = per_affordance_rows(variable.id, default, affordances=affordances, deployed=deployed)
        if variable.exposed_to and mode in _DETERMINISTIC_TENSOR_INITIALIZERS:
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
            exposed_to=list(variable.exposed_to),
            semantic_type=variable.semantic_type,
            bounds=None,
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
