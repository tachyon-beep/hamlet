"""Build a pack's function library from its declarations, before any level or expression is read."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from townlet.config.functions_config import FunctionsConfig
from townlet.config.stratum_config import StratumConfig
from townlet.config.variables_config import VariablesConfig
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError, CompilationMessage
from townlet.universe.families import PACK_FUNCTIONS, PACK_GROUPS, FamilyValues, RequiredConfig, lowered_variables
from townlet.universe.source_map import SourceMap, variable_location_key
from townlet.universe.stages import CompilationStage
from townlet.vfs.functions import FunctionLibrary, FunctionProgram, compile_functions
from townlet.vfs.namespace import ExpressionSource, Namespace
from townlet.vfs.schema import VariableScope, variable_element_shape
from townlet.world.expression.checked import ExpressionCheckError, Origin
from townlet.world.expression.functions import FunctionFacts

_STRATUM = RequiredConfig("stratum", StratumConfig)


def pack_namespace(variables: VariablesConfig, facts: FunctionFacts) -> Namespace:
    """Every declared state by name, before collections are bound."""
    return Namespace(
        variables=[(v.id, v.scope, v.type, variable_element_shape(v)) for v in variables.declarations if v.scope != VariableScope.ITEM],
        item_profiles={profile: {v.id: v.type for v in variables.for_item_profile(profile)} for profile in variables.item_profiles},
    ).with_function_facts(facts)


def pack_functions(values: FamilyValues, source_map: SourceMap, experiment_dir: Path) -> FunctionLibrary | None:
    """The pack's functions, each checked on its own. None when it declares none. Problems stay on the library."""
    config: FunctionsConfig | None = PACK_FUNCTIONS.read(values)
    if config is None:
        return None
    variables = lowered_variables(values)
    groups = PACK_GROUPS.read(values)
    rank = _STRATUM.read(values).stratum.substrate.rank
    bounds = {v.id: v.bounds for v in variables.declarations if v.item_profile is None and v.bounds is not None}
    item_bounds = {
        profile: {v.id: v.bounds for v in variables.for_item_profile(profile) if v.bounds is not None}
        for profile in variables.item_profiles
    }
    # A body may read what only some item groups hold. Each call is checked against the groups it can meet.
    bounds.update({f"item.{name}": bound for state in item_bounds.values() for name, bound in state.items()})
    facts = FunctionFacts(
        position_rank=rank,
        affordances=frozenset(affordance.name for affordance in groups.affordances),
        deployed={},
        bounds=bounds,
        item_bounds=item_bounds,
        day_lengths={},
    )
    namespace = pack_namespace(variables, facts).with_collections(
        collections=groups.collections, item_groups=tuple(group.name for group in groups.of_kind("item"))
    )

    def locate(pointer: str) -> Origin:
        key = f"{PACK_FUNCTIONS.key}:{pointer}"
        origin = source_map.lookup_origin(key)
        return Origin(experiment_dir, 1, 1, key) if origin is None else origin

    def declared_at(name: str) -> str:
        return source_map.lookup(variable_location_key(None, name)) or name

    return compile_functions(
        config,
        namespace=namespace,
        variables={v.id: v for v in variables.declarations if v.scope != VariableScope.ITEM},
        rank=rank,
        locate=locate,
        declared_at=declared_at,
    )


def pack_programs(library: FunctionLibrary | None, sources: Mapping[str, ExpressionSource]) -> dict[str, FunctionProgram]:
    """Each writing function's steps over the pack's state. A function nothing attaches is refused here all the same."""
    if library is None:
        return {}
    try:
        return library.programs(sources)
    except ExpressionCheckError as exc:
        issues = [
            CompilationMessage(code=ErrorCode.FUNCTION_BODY if code is None else code, message=message, location=exc.origin.location)
            for code, message in exc.problems
        ]
        raise CompilationError(CompilationStage.SHARED.label, issues) from exc
