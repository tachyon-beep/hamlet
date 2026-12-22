"""Lower authored level clock references against the variable declarations."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from townlet.config.groups_config import GroupBindingError, GroupsConfig, WorldVariablesConfig
from townlet.config.level_config import AuthoredLevelConfig, ClockReference, LevelConfig
from townlet.config.variables_config import VariablesConfig
from townlet.universe.compilers.functions import pack_functions
from townlet.universe.declarations import Decl
from townlet.universe.error_codes import ErrorCode
from townlet.universe.families import lowered_items, lowered_variables, scope_values, typed_decl
from townlet.universe.fixed_settings import practice_path
from townlet.vfs.namespace import GLOBAL_EXPRESSION, Namespace
from townlet.vfs.schema import VariableScope
from townlet.world.expression import Variable
from townlet.world.expression.checked import ExpressionCheckError, Origin, check_expr
from townlet.world.expression.references import ENGINE_TICK

if TYPE_CHECKING:
    from pydantic import BaseModel

    from townlet.universe.declarations import DeclarationStore
    from townlet.universe.errors import CompilationErrorCollector
    from townlet.vfs.functions import FunctionLibrary


@dataclass(frozen=True)
class ClockPeriods:
    """Ambient clocks found in a declaration roster, including invalid periods."""

    periods: dict[str, int | None]
    global_locations: dict[str, str]
    invalid_expressions: frozenset[str]

    def resolve(self, authored: AuthoredLevelConfig) -> LevelConfig:
        day_length = authored.day_length
        if isinstance(day_length, ClockReference):
            target = day_length.period_of
            if target not in self.periods:
                message = "day_length.period_of must identify a declared global temporal ambient-tick cyclical variable"
                if target in self.global_locations:
                    message += f"; target declared at {self.global_locations[target]}"
                raise ValueError(message)
            day_length = self.periods[target]
            if day_length is None:
                raise ValueError(
                    "Clock period must be a finite positive integer. Declare the clock with type: int and an integer initial value. "
                    f"Target declared at {self.global_locations[target]}"
                )
        elif day_length is not None and self.periods:
            targets = ", ".join(self.global_locations[target] for target in self.periods)
            raise ValueError(
                "A literal day_length beside a declared clock is refused: the clock declaration is the sole authority for "
                f"its period, so link it with day_length.period_of; clock declaration(s): {targets}"
            )
        return LevelConfig.model_validate({**authored.model_dump(), "day_length": day_length})


def collect_clock_periods(
    variables: VariablesConfig,
    raw_declarations: Sequence[Mapping[str, Any]],
    *,
    functions: FunctionLibrary | None,
    at: Callable[[str], Origin],
    errors: CompilationErrorCollector,
) -> ClockPeriods:
    """Identify ambient tick sources with the same checks for YAML and artifact loading."""
    namespace = Namespace.of_registry((var for var in variables.declarations if var.scope != VariableScope.ITEM), item_profiles={})
    namespace = namespace.with_functions(functions)
    periods: dict[str, int | None] = {}
    global_locations: dict[str, str] = {}
    invalid_expressions: set[str] = set()
    for index, (variable, raw_variable) in enumerate(zip(variables.for_scope(VariableScope.GLOBAL), raw_declarations, strict=True)):
        prefix = f"declarations[{index}]"
        global_locations[variable.id] = at(prefix).location
        if (
            variable.expression is None
            or variable.normalization is None
            or variable.semantic_type != "temporal"
            or variable.normalization.kind != "cyclical_sin_cos"
        ):
            continue
        try:
            ast = check_expr(variable.expression, at(f"{prefix}.expression"), GLOBAL_EXPRESSION, namespace).ast
        except ExpressionCheckError as exc:
            invalid_expressions.add(variable.id)
            if functions is not None and functions.problems:
                for problem in functions.problems:
                    errors.add(problem.message, code=ErrorCode(problem.code), location=problem.origin.location)
                break  # The rest cannot be told apart from clocks until the functions are sound.
            for kind, message in exc.problems:
                errors.add(message, code=ErrorCode.VFS_PROFILE_COMPILE if kind is None else kind, location=exc.origin.location)
            continue
        if not (isinstance(ast, Variable) and ast.name == ENGINE_TICK):
            continue
        # The normalized float can hide a boolean or string in the source transport.
        period = raw_variable["normalization"]["period"]
        if (
            variable.type == "int"
            and isinstance(period, (int, float))
            and not isinstance(period, bool)
            and math.isfinite(period)
            and period > 0
            and int(period) == period
        ):
            periods[variable.id] = int(period)
        else:
            periods[variable.id] = None
    return ClockPeriods(periods, global_locations, frozenset(invalid_expressions))


def _registry_collisions(world: Decl[WorldVariablesConfig], owners: Decl[GroupsConfig], errors: CompilationErrorCollector) -> bool:
    """World variables, agent members and shared affordance columns use one registry."""
    seen = {variable.id: world.at(f"declarations[{index}].id") for index, variable in enumerate(world.value.declarations)}
    found = False
    checked_affordances = False
    for index, group in enumerate(owners.value.groups):
        if group.kind == "item":
            continue
        if group.kind == "affordance":
            if checked_affordances:
                continue
            checked_affordances = True
        for position, member in enumerate(group.members):
            origin = owners.at(f"groups[{index}].members[{position}].id")
            if member.id in seen:
                found = True
                errors.add(
                    f"Duplicate variable identifier '{member.id}'; first declared at {seen[member.id].location}",
                    code=ErrorCode.DECLARATION_COLLISION,
                    location=origin.location,
                )
            else:
                seen[member.id] = origin
    return found


def lower_level(
    store: DeclarationStore, parsed: Mapping[tuple[str | None, str], Decl[BaseModel]]
) -> dict[tuple[str | None, str], Decl[BaseModel]]:
    """Produce resolved level settings without replacing its authored declaration."""
    profiles = store.raw_decl("variables", None)
    groups = store.raw_decl("groups", None)
    if profiles is None or groups is None or (None, "variables") not in parsed or (None, "groups") not in parsed:
        return {}  # Invalid declarations cannot establish a clock roster.
    if _registry_collisions(
        typed_decl(parsed[None, "variables"], WorldVariablesConfig),
        typed_decl(parsed[None, "groups"], GroupsConfig),
        store.errors,
    ):
        return {}
    values = scope_values(parsed, None)
    try:
        variables = lowered_variables(values)
        if store.raw_decl("items", None) is None or (None, "items") in parsed:
            lowered_items(values)
    except GroupBindingError as exc:
        for family, pointer in exc.sites:
            origin = parsed[None, family].at(pointer)
            store.errors.add(str(exc), code=ErrorCode.LOAD_ERROR, location=origin.location)
        return {}
    except ValueError as exc:
        store.errors.add(str(exc), code=ErrorCode.LOAD_ERROR, location=groups.origin.location)
        return {}
    functions = None
    if store.raw_decl("functions", None) is not None:
        if (None, "functions") not in parsed or (None, "stratum") not in parsed:
            return {}  # Their refusals come first. A clock can be spelled through a function.
        functions = pack_functions(values, store.source_map, store.experiment_dir)
    clocks = collect_clock_periods(
        variables,
        profiles.value["declarations"],
        functions=functions,
        at=profiles.at,
        errors=store.errors,
    )
    adjusted: dict[tuple[str | None, str], Decl[BaseModel]] = {}
    for scope in store.level_names:
        declaration = parsed.get((scope, "level"))
        if declaration is None:
            continue
        authored = typed_decl(declaration, AuthoredLevelConfig).value
        if isinstance(authored.day_length, ClockReference) and authored.day_length.period_of in clocks.invalid_expressions:
            continue  # The expression failure already identifies the offending variable.
        try:
            value = clocks.resolve(authored)
        except ValueError as exc:
            message = str(exc)
            field = declaration.at("day_length.period_of")
            if isinstance(authored.day_length, ClockReference):
                path = practice_path(store, scope, frozenset({authored.day_length.period_of}))
                if path is not None:
                    message += (
                        ". The clock is fixed when the pack compiles, so a stage of practice cannot change it: "
                        f"{path} → level.day_length.period_of ({field.location})"
                    )
            store.errors.add(message, code=ErrorCode.CLOCK_REFERENCE, location=field.location)
            continue
        adjusted[scope, "level"] = Decl(declaration.family, declaration.scope, value, declaration.origins)
    return adjusted
