"""Lower a level's practice plan and candidate rule, and explain what each stage changes."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import torch

from townlet.config.variables_config import VariableDeclaration, VariablesConfig
from townlet.curriculum.practice_program import CandidateProgram, PracticeProgram, PracticeSetting, PracticeTransition, record_values
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError, CompilationMessage
from townlet.universe.parsed_pack import ParsedLevel
from townlet.universe.source_map import SourceMap, locate, variable_location_key
from townlet.universe.stages import CompilationStage
from townlet.vfs.namespace import SymbolKind
from townlet.vfs.schema import VariableScope
from townlet.world.expression.ast_nodes import ASTNode, BinaryOp, Constant, OperatorType, UnaryOp, Variable, read_paths, rewrite
from townlet.world.expression.checked import Expr
from townlet.world.expression.domain import ExpressionDomainError
from townlet.world.expression.proofs import constant_value, is_constant


def _refused(rule: Expr, message: str) -> CompilationError:
    return CompilationError(
        CompilationStage.LEVELS.label, [CompilationMessage(code=ErrorCode.PRACTICE, message=message, location=rule.origin.location)]
    )


def _stage_table(rule: Expr, names: tuple[str, ...], *, row: str, column: str, live: torch.Tensor) -> list[list[bool]]:
    """Decide ``rule`` for every pair of stages. A pair outside ``live`` may be undefined."""
    count = len(names)
    stages = torch.arange(count, dtype=torch.int64, device="cpu")
    facts = {row: stages.repeat_interleave(count), column: stages.repeat(count)}
    try:
        values = record_values(rule, facts, live=live.reshape(-1))
    except ExpressionDomainError as error:
        a, b = divmod(error.worlds[0], count)
        raise _refused(rule, f"{rule.origin.pointer} has no value when {row} is '{names[a]}' and {column} is '{names[b]}'") from error
    table: list[list[bool]] = values.reshape(count, count).tolist()
    return table


def lower_practice(level: ParsedLevel, checked: Mapping[str, Expr], variables: VariablesConfig) -> PracticeProgram | None:
    plan = level.practice
    if plan is None:
        return None
    prefix = f"levels/{level.name}/practice:"
    names = tuple(stage.name for stage in plan.stages)
    count = len(names)
    ordered = sorted(enumerate(plan.transitions), key=lambda entry: (names.index(entry[1].source), entry[1].order))
    transitions = tuple(
        PracticeTransition(
            source=names.index(entry.source),
            target=names.index(entry.target),
            order=entry.order,
            when=entry.when,
            location=checked[f"{prefix}transitions[{index}].when"].origin.location,
        )
        for index, entry in ordered
    )
    eligibility = _stage_table(
        checked[f"{prefix}replay.eligible"],
        names,
        row="active_stage",
        column="collected_stage",
        live=torch.ones((count, count), dtype=torch.bool, device="cpu"),
    )
    kept_scales = None
    if plan.replay.keep_reward_scale is not None:
        changes = torch.zeros((count, count), dtype=torch.bool, device="cpu")
        for transition in transitions:
            changes[transition.source, transition.target] = True
        kept = _stage_table(checked[f"{prefix}replay.keep_reward_scale"], names, row="previous_stage", column="active_stage", live=changes)
        kept_scales = tuple(
            tuple(value if made else None for value, made in zip(row, admitted, strict=True))
            for row, admitted in zip(kept, changes.tolist(), strict=True)
        )
    types = {variable.id: variable.type for variable in variables.for_scope(VariableScope.GLOBAL)}
    settings = []
    for name in plan.stages[0].settings:
        kind = types[name]
        values = tuple(stage.settings[name] for stage in plan.stages)
        if kind == "scalar":
            values = tuple(float(value) for value in values)
        settings.append(PracticeSetting(name, kind, values))
    return PracticeProgram(
        stage_names=names,
        initial_stage=names.index(plan.initial),
        window_size=plan.window.size,
        clear_on_change=plan.window.on_change == "clear",
        settings=tuple(settings),
        transitions=transitions,
        conditions=tuple(checked[f"{prefix}transitions[{index}].when"] for index, _ in ordered),
        eligibility=tuple(tuple(row) for row in eligibility),
        priority_rule=checked[f"{prefix}replay.priority"] if plan.replay.priority is not None else None,
        kept_scales=kept_scales,
    )


def lower_candidate(level: ParsedLevel, checked: Mapping[str, Expr]) -> CandidateProgram | None:
    declared = level.candidate
    if declared is None:
        return None
    return CandidateProgram(
        measure=declared.measure,
        every=declared.every,
        compare_within=declared.compare_within,
        min_samples=declared.min_samples,
        rule=checked[f"levels/{level.name}/candidate:replace"],
    )


@dataclass(frozen=True)
class ReadingSite:
    """One calculation outside the named formulas, with the world variables it names."""

    #: What finds the calculation in the table or declaration that holds it.
    key: str
    reader: str
    reads: frozenset[str]
    location: str
    #: The attached movement function that this line runs for. None anywhere else.
    movement: str | None

    @classmethod
    def of_expression(cls, key: str, expr: Expr, location: str) -> ReadingSite:
        """A name that belongs to the rule itself, such as a practice rule's own ``stage``, reads no variable."""
        family, _, field = key.partition(":")
        reads = frozenset(read.name for read in expr.reads if read.kind == SymbolKind.VARIABLE)
        return cls(key, f"{family.rpartition('/')[2]}:{field}", reads, location, None)


@dataclass(frozen=True)
class SettingReader:
    """One use of a practice setting: a calculation that reads it, or its publication to the agent."""

    setting: str
    #: The named formulas between the setting and this reader, nearest the setting first.
    via: tuple[str, ...]
    reader: str
    location: str
    #: None for a named formula and for an observation.
    site: ReadingSite | None


def setting_readers(
    program: PracticeProgram, variables: VariablesConfig, formulas: Mapping[str, ASTNode], sites: Iterable[ReadingSite], sources: SourceMap
) -> Iterator[SettingReader]:
    """Every reader of a setting, directly or through named formulas. ``sites`` holds every other calculation of the level."""
    ordered = sorted(sites, key=lambda site: (site.key, site.reader))
    published = {variable.id for variable in variables.declarations if variable.exposed_to and variable.item_profile is None}
    for setting in program.settings:
        paths: dict[str, tuple[str, ...]] = {setting.variable: ()}
        pending = [setting.variable]
        while pending:
            name = pending.pop(0)
            for formula, ast in formulas.items():
                if formula not in paths and name in read_paths(ast):
                    paths[formula] = (*paths[name], formula)
                    pending.append(formula)
                    location = locate(sources, f"{variable_location_key(None, formula)}:expression")
                    yield SettingReader(setting.variable, paths[name], f"variable {formula}", location, None)
        for name in sorted(paths.keys() & published):
            location = locate(sources, variable_location_key(None, name))
            yield SettingReader(setting.variable, paths[name], "agent observation", location, None)
        for site in ordered:
            # A site can read the setting directly and through a formula. Report the shortest way in.
            found = sorted((paths[name] for name in site.reads if name in paths), key=lambda path: (len(path), path))
            if found:
                yield SettingReader(setting.variable, found[0], site.reader, site.location, site)


def _decided(root: ASTNode, values: Mapping[str, bool | int | float], formulas: Mapping[str, ASTNode]) -> ASTNode:
    """Replace settings and the formulas over them, and settle each logical operator one side decides."""
    done: dict[int, ASTNode] = {}

    def visit(node: ASTNode) -> ASTNode:
        if id(node) not in done:
            if isinstance(node, Variable):
                done[id(node)] = _decided_name(node, values, formulas, visit)
            else:
                done[id(node)] = _decided_operator(rewrite(node, visit))
        return done[id(node)]

    return visit(root)


def _decided_name(
    node: Variable, values: Mapping[str, bool | int | float], formulas: Mapping[str, ASTNode], visit: Callable[[ASTNode], ASTNode]
) -> ASTNode:
    if node.name in values:
        return Constant(values[node.name])
    if node.name in formulas:
        inner = visit(formulas[node.name])
        return inner if is_constant(inner) else node
    return node


def _decided_operator(node: ASTNode) -> ASTNode:
    if isinstance(node, BinaryOp) and node.op in (OperatorType.AND, OperatorType.OR):
        deciding = node.op == OperatorType.OR
        sides = [(side, _truth(side)) for side in (node.left, node.right)]
        if any(truth is deciding for _, truth in sides):
            return Constant(deciding)
        open_sides = [side for side, truth in sides if truth is None]
        if len(open_sides) == 1:
            return open_sides[0]
    if isinstance(node, UnaryOp) and node.op == OperatorType.NOT and (truth := _truth(node.operand)) is not None:
        return Constant(not truth)
    return node


def _truth(node: ASTNode) -> bool | None:
    if isinstance(node, Constant) and isinstance(node.value, bool):
        return node.value
    if not is_constant(node):
        return None
    value = constant_value(node, None)
    return None if value is None else bool(value)


def stage_openings(program: PracticeProgram, formulas: Mapping[str, ASTNode], gates: Mapping[str, Expr]) -> dict[str, list[bool | None]]:
    """What each stage decides about each gate: open, closed, or left to the rest of its condition (None).

    Gates that no setting reaches are left out.
    """
    openings: dict[str, list[bool | None]] = {}
    reached = {setting.variable for setting in program.settings}
    while grown := {name for name, ast in formulas.items() if name not in reached and reached & read_paths(ast)}:
        reached |= grown
    for name, gate in gates.items():
        if reached & read_paths(gate.ast):
            openings[name] = [
                _truth(_decided(gate.ast, {setting.variable: setting.values[stage] for setting in program.settings}, formulas))
                for stage in range(len(program.stage_names))
            ]
    return openings


def practice_setting_problem(variable: VariableDeclaration | None, name: str) -> str | None:
    """Why the plan cannot hold ``name`` fixed for an episode."""
    if variable is None:
        return f"'{name}' is not a declared variable"
    if variable.scope != VariableScope.GLOBAL:
        return f"'{name}' has {variable.scope.value} scope. A practice setting is a global variable: one value for the whole world"
    if variable.type not in ("int", "bool", "scalar"):
        return f"'{name}' has type {variable.type}. A practice setting is an int, bool or scalar"
    if variable.lifetime != "episode":
        return f"'{name}' has lifetime: {variable.lifetime}. A practice setting holds for one episode, so declare lifetime: episode"
    if variable.expression is not None:
        return f"'{name}' is computed by '{variable.expression}'. Set one of the formula's inputs instead"
    if "engine" not in variable.writable_by:
        return f"'{name}' denies the engine write that sets it. Declare writable_by: [engine]"
    return None


def setting_value_problem(variable: VariableDeclaration, value: Any) -> str | None:
    """Why ``value`` does not fit the declared variable. The declaration's own initial-value rules decide."""
    if variable.type == "scalar" and (isinstance(value, bool) or not isinstance(value, int | float)):
        return f"{value!r} is not a number, and '{variable.id}' is a scalar"
    if variable.type == "int" and type(value) is not int:
        return f"{value!r} is not an integer, and '{variable.id}' is an int"
    if variable.type == "bool" and type(value) is not bool:
        return f"{value!r} is not true or false, and '{variable.id}' is a bool"
    try:
        VariableDeclaration.model_validate({**variable.model_dump(exclude_unset=True), "initial_value": value})
    except ValueError as error:
        errors = getattr(error, "errors", None)
        if errors is None:
            return str(error)
        reasons = (str(issue["msg"]).removeprefix("Value error, ") for issue in errors(include_url=False))
        return "; ".join(reasons).replace("initial_value", "value")
    return None
