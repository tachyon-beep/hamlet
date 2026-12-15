"""Lower authored level clock references against the variable declarations."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from townlet.config.level_config import AuthoredLevelConfig, ClockReference, LevelConfig
from townlet.config.variables_config import VariablesConfig
from townlet.universe.declarations import Decl
from townlet.universe.error_codes import ErrorCode
from townlet.universe.families import typed_decl
from townlet.vfs.namespace import GLOBAL_EXPRESSION, Namespace
from townlet.vfs.schema import VariableScope
from townlet.world.expression import Variable
from townlet.world.expression.checked import ExpressionCheckError, Origin, check_expr
from townlet.world.expression.references import ENGINE_TICK

if TYPE_CHECKING:
    from pydantic import BaseModel

    from townlet.universe.declarations import DeclarationStore
    from townlet.universe.errors import CompilationErrorCollector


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
                raise ValueError(f"Clock period must be a finite positive integer; target declared at {self.global_locations[target]}")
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
    at: Callable[[str], Origin],
    errors: CompilationErrorCollector,
) -> ClockPeriods:
    """Identify ambient tick sources with the same checks for YAML and artifact loading."""
    namespace = Namespace(
        variables=[
            (var.id, var.scope, var.type, tuple(var.shape or ())) for var in variables.declarations if var.scope != VariableScope.ITEM
        ],
        item_profiles={},
    )
    periods: dict[str, int | None] = {}
    global_locations: dict[str, str] = {}
    invalid_expressions: set[str] = set()
    for index, (variable, raw_variable) in enumerate(zip(variables.declarations, raw_declarations, strict=True)):
        if variable.scope != VariableScope.GLOBAL:
            continue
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
            for kind, message in exc.problems:
                errors.add(message, code=ErrorCode.VFS_PROFILE_COMPILE if kind is None else kind, location=exc.origin.location)
            continue
        if not (isinstance(ast, Variable) and ast.name == ENGINE_TICK):
            continue
        # The normalized float can hide a boolean or string in the source transport.
        period = raw_variable["normalization"]["period"]
        if (
            variable.type == "scalar"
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


def lower_level(
    store: DeclarationStore, parsed: Mapping[tuple[str | None, str], Decl[BaseModel]]
) -> dict[tuple[str | None, str], Decl[BaseModel]]:
    """Produce resolved level settings without replacing its authored declaration."""
    profiles = store.raw_decl("variables", None)
    variables = parsed.get((None, "variables"))
    if profiles is None or variables is None:
        return {}  # Missing or invalid variables cannot establish a clock roster.
    clocks = collect_clock_periods(
        typed_decl(variables, VariablesConfig).value,
        profiles.value["declarations"],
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
            store.errors.add(str(exc), code=ErrorCode.CLOCK_REFERENCE, location=declaration.at("day_length.period_of").location)
            continue
        adjusted[scope, "level"] = Decl(declaration.family, declaration.scope, value, declaration.origins)
    return adjusted
