"""Resolve the authored expression operands of declaration families before lowering."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from townlet.config.effects_config import CommandConfig, EffectScope
from townlet.config.measures_config import FinalExpression
from townlet.config.rules_config import effective_rule_sources
from townlet.config.terminals_config import TerminalConfig
from townlet.effects.compiler import CommandListChecker, spawn_target_literal_refusal
from townlet.effects.limits import ExecutionLimits
from townlet.effects.parser import CommandParser
from townlet.effects.schema import CommandNode
from townlet.effects.sites import CommandSite
from townlet.identity import identity
from townlet.universe.compilers.effects import EFFECT_HOOKS, effect_key, interaction_pipelines
from townlet.universe.compilers.functions import pack_namespace
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationErrorCollector
from townlet.universe.parsed_pack import ParsedPack
from townlet.universe.source_map import SourceMap
from townlet.universe.stages import CompilationStage
from townlet.universe.validation.execution_limits import resolve_execution_limits
from townlet.universe.validation.semantics import validate_resolved_training
from townlet.universe.validation.spawn_cycles import validate_spawn_cycles
from townlet.vfs.namespace import (
    ACTION_PREDICATE,
    AFFORDANCE_PIPELINE,
    AGENT_EXPRESSION,
    ANY_ITEM,
    CANDIDATE_RULE,
    EFFECT_DURATION,
    EFFECT_PIPELINE,
    GLOBAL_EXPRESSION,
    INTERACTION_PIPELINE,
    PRACTICE_TRANSITION,
    REPLAY_ELIGIBILITY,
    REPLAY_PRIORITY,
    REWARD_SCALE_RULE,
    SPAWN_PREDICATE,
    TERMINAL_PREDICATE,
    TRANSITION_RULE,
    TRANSITION_WRITE,
    ItemBinding,
    Namespace,
    ReadContext,
    SymbolKind,
    action_write_context,
    profile_read_context,
)
from townlet.vfs.schema import VariableScope, variable_element_shape
from townlet.world.expression.checked import Expr, ExpressionCheckError, Origin, check_expr, stale_reduction_reads
from townlet.world.expression.functions import REQUIRES_RANDOM, FunctionFacts
from townlet.world.expression.proofs import ConstantIndices
from townlet.world.expression.references import ENGINE_TICK
from townlet.world.expression.types import IndexRangeError


@dataclass(frozen=True)
class CheckedExpressions:
    """Pack and per-level expression bindings keyed by authored field identity."""

    sites: Mapping[str, Expr]
    levels: Mapping[str, Mapping[str, Expr]]
    commands: Mapping[str, tuple[CommandNode, ...]]
    #: Operands of pack-scope declarations (custom actions, item commands) that are checked in
    #: each level's namespace. They are required to check identically at every level, so the
    #: pack families' identities resolve against them without naming a level.
    pack_operands: Mapping[str, Expr]
    #: The bounds every command program in the pack runs under (None: no program, no limits).
    execution_limits: ExecutionLimits | None

    def target_types(self) -> dict[str, str]:
        """The checked type of every expression ``spawn_effect`` target, by its authored key.

        A command's type does not depend on the level that checked it (variable types are pack-wide).
        """
        types: dict[str, str] = {}
        for exprs in (self.sites, *self.levels.values()):
            for key, expr in exprs.items():
                if key.endswith(".target"):
                    types[key] = expr.type
        return types


def _registry_roster(raw: ParsedPack) -> list[tuple[str, VariableScope, str, tuple[int, ...]]]:
    return [(v.id, v.scope, v.type, variable_element_shape(v)) for v in raw.variables.declarations if v.scope != VariableScope.ITEM]


def _function_facts(raw: ParsedPack) -> FunctionFacts:
    return FunctionFacts(
        position_rank=raw.stratum.stratum.substrate.rank,
        day_lengths={
            name: (
                level.settings.day_length if raw.stratum.stratum.temporal_support == "enabled" and level.settings.active_temporal else None
            )
            for name, level in raw.levels.items()
        },
        affordances=frozenset(a.name for level in raw.levels.values() for a in level.affordances.affordances),
        deployed={name: frozenset(level.settings.enabled_affordances) for name, level in raw.levels.items()},
        bounds={v.id: v.bounds for v in raw.variables.declarations if v.item_profile is None and v.bounds is not None},
        item_bounds={
            profile: {v.id: v.bounds for v in raw.variables.for_item_profile(profile) if v.bounds is not None}
            for profile in raw.variables.item_profiles
        },
    )


def _namespace(raw: ParsedPack, facts: FunctionFacts) -> Namespace:
    namespace = pack_namespace(raw.variables, facts).with_functions(raw.function_library)
    return namespace.with_collections(
        collections=raw.groups.collections, item_groups=tuple(group.name for group in raw.groups.of_kind("item"))
    )


def _level_facts(facts: FunctionFacts, name: str) -> FunctionFacts:
    return replace(facts, deployed={name: facts.deployed[name]}, day_lengths={name: facts.day_lengths[name]})


def level_namespace(raw: ParsedPack, name: str) -> Namespace:
    """The namespace a level's own expressions resolve in: only its deployed affordances and clock."""
    facts = _function_facts(raw)
    return _namespace(raw, _level_facts(facts, name))


def _pack_operands(levels: Mapping[str, Mapping[str, Expr]]) -> dict[str, Expr]:
    """The pack-family operands, as every level checks them.

    A pack operand is checked once per level, in a namespace scoped to the level's clock and
    deployed affordances (``level_namespace``). Deployment only adds refusals; the
    checked form (ast, type, rows, reads, context) carries no level fact, so every level that
    accepts an operand checks it to the same identity, and the first level's form stands for all.
    """
    operands: dict[str, Expr] = {}
    for name, table in levels.items():
        for key, expr in table.items():
            if key.startswith("levels/"):
                continue
            if key not in operands:
                operands[key] = expr
                continue
            # An engine defect, never an authored error: no pack can make a pack operand check
            # differently by level unless a level fact has leaked into a per-level namespace.
            assert identity(expr) == identity(operands[key]), (key, name)
    return operands


def expression_origin(source_map: SourceMap | None, experiment_dir: Path, key: str) -> Origin:
    """Locate a checked expression the same way during compilation and cache comparison."""
    if source_map is not None and (origin := source_map.lookup_origin(key)) is not None:
        return origin
    return Origin(experiment_dir, 1, 1, key)


def resolve_expressions(raw: ParsedPack, source_map: SourceMap | None) -> CheckedExpressions:
    """Check every authored operand in the namespace that will supply its reads."""
    errors = CompilationErrorCollector(stage=CompilationStage.RESOLVE.label)
    library = raw.function_library
    if library is not None:
        for problem in library.problems:
            errors.add(problem.message, code=ErrorCode(problem.code), location=problem.origin.location)
        errors.check_and_raise()  # A call to a refused function would only repeat its fault.
    roster = raw.variables.declarations
    registry = _registry_roster(raw)
    agent_expressions = frozenset(v.id for v in roster if v.scope == VariableScope.AGENT and v.expression is not None)
    facts = _function_facts(raw)
    pack_namespace = _namespace(raw, facts)
    sites: dict[str, Expr] = {}
    levels: dict[str, Mapping[str, Expr]] = {}
    conditional: set[str] = set()

    def bind(
        into: dict[str, Expr],
        text: str,
        key: str,
        context: ReadContext,
        namespace: Namespace,
        code: str,
        expected: str | None,
        owner: str | None,
    ) -> frozenset[str]:
        """Check ``text`` at ``key`` into ``into``, or report why not; the read paths its context refused."""
        origin = expression_origin(source_map, raw.experiment_dir, key)
        location = key
        if source_map is not None:
            location = origin.location
        try:
            expr = check_expr(text, origin, context, namespace)
        except ExpressionCheckError as exc:
            for kind, message in exc.problems:
                diagnostic = kind
                if kind is None:
                    diagnostic = code
                elif kind in {ErrorCode.EXPRESSION_SYNTAX, ErrorCode.EXPRESSION_INDEX} and code in {
                    ErrorCode.ITEM_SPAWN_CONDITION,
                    ErrorCode.EFFECT_SPAWN_TARGET,
                    ErrorCode.TERMINAL_PREDICATE,
                    ErrorCode.TERMINAL_REWARD,
                }:
                    diagnostic = code
                if owner is not None:
                    message = f"{owner}: {message}"
                errors.add(message, code=diagnostic, location=location)
            return exc.refused
        else:
            if (
                context not in (TRANSITION_WRITE, TRANSITION_RULE)
                and context not in (GLOBAL_EXPRESSION, AGENT_EXPRESSION)
                and expr.rows not in {"scalar", "agent"}
            ):
                errors.add(f"{key}: {context.label} does not admit {expr.rows}-shaped values.", code=code, location=location)
                return frozenset()
            if code == ErrorCode.EFFECT_SPAWN_TARGET and not expr.reads:
                errors.add(spawn_target_literal_refusal(text), code=code, location=location)
            elif expected is not None and (expr.type not in {"int", "float"} if expected == "numeric" else expr.type != expected):
                message = f"{key}: condition {text!r} is {expr.type}, not {expected}."
                if code == ErrorCode.ITEM_SPAWN_CONDITION:
                    message = f"{owner}: expression {text!r} must return {expected}, got {expr.type}."
                errors.add(message, code=code, location=location)
            elif code == ErrorCode.TERMINAL_PREDICATE and not expr.reads:
                errors.add(f"{key}: a terminal predicate must read state.", code=code, location=location)
            elif context in (GLOBAL_EXPRESSION, TRANSITION_RULE) and (stale := stale_reduction_reads(expr.ast, agent_expressions)):
                for message in stale:
                    errors.add(f"{owner}: {message}" if owner is not None else f"{key}: {message}", code=code, location=location)
            else:
                into[key] = expr
        return frozenset()

    def bind_record(into: dict[str, Expr], text: str, key: str, context: ReadContext, expected: str) -> None:
        """Check a rule over a training record. It reads the record's named facts and nothing of a world."""
        code = ErrorCode.PRACTICE
        if context is CANDIDATE_RULE:
            code = ErrorCode.CANDIDATE
        owner = f"{key.partition(':')[2]} reads only {', '.join(context.locals)}"
        bind(into, text, key, context, Namespace(variables=(), item_profiles={}).with_functions(library), code, expected, owner)
        if key in into and any(read.kind != SymbolKind.LOCAL for read in into[key].reads):
            errors.add(f"{owner}: '{ENGINE_TICK}' belongs to a world, not to the record.", code=code, location=locate(key))
            del into[key]

    parser = CommandParser()

    def locate(key: str) -> str:
        """Where ``key`` was authored, as ``bind`` reports it."""
        if source_map is None:
            return key
        return expression_origin(source_map, raw.experiment_dir, key).location

    command_trees: dict[str, tuple[CommandNode, ...]] = {}

    def pipeline(
        into: dict[str, Expr],
        commands: Iterable[CommandConfig],
        prefix: str,
        owner: str,
        context: ReadContext,
        namespace: Namespace,
        site: CommandSite,
    ) -> None:
        if prefix not in command_trees:
            command_trees[prefix] = tuple(parser.parse_command(command) for command in commands)

        def check(key: str, text: str, binding: ReadContext, namespace: Namespace) -> tuple[Expr | None, frozenset[str]]:
            code = ErrorCode.EFFECT_COMPILE
            if key.endswith(".target"):
                code = ErrorCode.EFFECT_SPAWN_TARGET
            refused = bind(into, text, key, binding, namespace, code, None, owner)
            for guard in checker.guards:
                if guard is None:
                    conditional.add(key)
                    break
                condition = into.get(guard[0])
                if condition is None or condition.type != "bool" or indices.value(condition.ast) != guard[1]:
                    conditional.add(key)
                    break
            return into.get(key), refused

        def refuse(key: str, message: str) -> None:
            errors.add(f"{owner}: {message}", code=ErrorCode.EFFECT_COMPILE, location=locate(key))

        checker = CommandListChecker(namespace, check=check, refuse=refuse, locate=locate, site=site)
        checker.check_list(command_trees[prefix], prefix, context)

    for index, v in enumerate(roster):
        if v.expression is not None:
            context = profile_read_context(v.scope)
            bind(
                sites,
                v.expression,
                raw.variables.expression_site(index),
                context,
                pack_namespace,
                ErrorCode.VFS_PROFILE_COMPILE,
                None,
                f"Variable {v.id!r}",
            )

    indices = ConstantIndices(
        {
            v.id: (v.type, expr.ast)
            for index, v in enumerate(roster)
            if v.scope == VariableScope.GLOBAL
            and v.type in {"int", "bool"}
            and (expr := sites.get(raw.variables.expression_site(index))) is not None
            and expr.type == v.type
        }
    )

    def unconditional(gate: Expr | None) -> bool:
        return gate is None or indices.value(gate.ast) == 1

    if raw.effects is not None:
        for index, effect in enumerate(raw.effects.effect_definitions):
            context = EFFECT_PIPELINE.with_item(ANY_ITEM if effect.scope == EffectScope.ITEM else None)
            if isinstance(effect.duration, str):
                bind(
                    sites,
                    effect.duration,
                    effect_key(index, "duration"),
                    EFFECT_DURATION.with_item(context.item),
                    pack_namespace,
                    ErrorCode.EFFECT_COMPILE,
                    None,
                    f"Effect {effect.id!r} duration",
                )
            for hook in EFFECT_HOOKS:
                pipeline(
                    sites,
                    getattr(effect, hook),
                    effect_key(index, hook),
                    f"Effect {effect.id!r}",
                    context,
                    pack_namespace,
                    CommandSite.EFFECT,
                )

    for name, level in raw.levels.items():
        level_facts = _level_facts(facts, name)
        level_ns = _namespace(raw, level_facts)
        checked: dict[str, Expr] = {}
        if raw.items is not None:
            for index, object_action in enumerate(raw.items.actions):
                predicate = replace(
                    INTERACTION_PIPELINE.with_item(ItemBinding(frozenset(raw.items.candidates(object_action)))),
                    label="an object selection predicate",
                    carries=INTERACTION_PIPELINE.carries - {REQUIRES_RANDOM},
                )
                bind(
                    checked,
                    object_action.where,
                    f"items:actions[{index}].where",
                    predicate,
                    level_ns,
                    ErrorCode.LEGALITY_PREDICATE,
                    "bool",
                    f"Action {object_action.name!r}",
                )
        for index, action in enumerate(raw.actions.actions.custom_actions):
            key = f"actions:custom_actions[{index}].when"
            bind(checked, action.when, key, ACTION_PREDICATE, level_ns, ErrorCode.LEGALITY_PREDICATE, "bool", None)
            if key in checked:
                checked[f"actions:{action.name}:when"] = checked.pop(key)
            write_context = action_write_context(source_bound=action.source_affordance is not None)
            for write_index, write in enumerate(action.writes):
                for field in ("expression", "condition"):
                    text = getattr(write, field)
                    if text is not None:
                        key = f"actions:custom_actions[{index}].writes[{write_index}].{field}"
                        bind(
                            checked,
                            text,
                            key,
                            write_context,
                            level_ns,
                            ErrorCode.VTC_WRITE_TYPE,
                            "bool" if field == "condition" else None,
                            f"Action {action.name!r}",
                        )
                        if key in checked:
                            site = f"actions:{action.name}:writes[{write_index}].{field}"
                            if site in checked:
                                errors.add(f"Duplicate action expression site {site!r}", code=ErrorCode.VTC_WRITE_TYPE, location=key)
                            checked[site] = checked.pop(key)
                if write.condition is not None:
                    gate = checked.get(f"actions:{action.name}:writes[{write_index}].condition")
                    if gate is None or not indices.value(gate.ast):
                        conditional.add(f"actions:{action.name}:writes[{write_index}].expression")
        for index, rule in enumerate(effective_rule_sources(level.rules)):
            key = f"levels/{name}/rules:rules[{index}]"
            condition = rule.condition
            if condition is not None:
                bind(checked, condition, f"{key}.condition", TRANSITION_RULE, level_ns, ErrorCode.VTC_WRITE_TYPE, "bool", None)
            rule_gate = checked.get(f"{key}.condition")
            rule_always = unconditional(rule_gate)
            requires_rule_gate = False
            for write_index, rule_write in enumerate(rule.writes):
                for field, text in (("expression", rule_write.expression), ("condition", rule_write.condition)):
                    if text is not None:
                        bind(
                            checked,
                            text,
                            f"{key}.writes[{write_index}].{field}",
                            TRANSITION_RULE,
                            level_ns,
                            ErrorCode.VTC_WRITE_TYPE,
                            "bool" if field == "condition" else None,
                            f"Transition rule {rule.id!r}",
                        )
                # Rule and write conditions form one logical AND. Either
                # side can discard a failure in the other for this write.
                target = f"{key}.writes[{write_index}]"
                write_gate = checked.get(f"{target}.condition")
                write_always = unconditional(write_gate)
                requires_rule_gate |= write_always
                if not rule_always:
                    conditional.add(f"{target}.condition")
                if not rule_always or not write_always:
                    conditional.add(f"{target}.expression")
            if not requires_rule_gate:
                conditional.add(f"{key}.condition")
        conditions: Sequence[TerminalConfig] = ()
        stops: Sequence[str] = ()
        if level.terminals is not None:
            conditions = level.terminals.terminals.conditions
            stops = level.terminals.terminals.stops
        prefix = f"levels/{name}/"
        for index, affordance in enumerate(level.affordances.affordances):
            for field in ("available_when", "requires"):
                bind(
                    checked,
                    getattr(affordance, field),
                    f"{prefix}affordances:affordances[{index}].{field}",
                    AFFORDANCE_PIPELINE,
                    level_ns,
                    ErrorCode.LEGALITY_PREDICATE,
                    "bool",
                    None,
                )
        for index, terminal in enumerate(conditions):
            key = f"{prefix}terminals:conditions[{index}]"
            bind(checked, terminal.when, f"{key}.when", TERMINAL_PREDICATE, level_ns, ErrorCode.TERMINAL_PREDICATE, "bool", None)
        if level.measures is not None:
            bindings = {f"{kind}.{fact.id}": "bool" for fact in conditions for kind in ("event", "rose")}
            bindings.update({f"selected.{identifier}": "bool" for identifier in stops})
            context = replace(TERMINAL_PREDICATE, label="a final measure", locals=bindings)
            for measure_name, measure in level.measures.measures.items():
                key = f"{prefix}measures:{measure_name}"
                bind(checked, measure.select, f"{key}.select", context, level_ns, ErrorCode.UAC_RES_MEASURE, "bool", None)
                if isinstance(measure.source, FinalExpression):
                    bind(
                        checked,
                        measure.source.expression,
                        f"{key}.source.expression",
                        context,
                        level_ns,
                        ErrorCode.UAC_RES_MEASURE,
                        "numeric",
                        None,
                    )
        plan = level.practice
        if plan is not None:
            for index, transition in enumerate(plan.transitions):
                bind_record(checked, transition.when, f"{prefix}practice:transitions[{index}].when", PRACTICE_TRANSITION, "bool")
            replay = f"{prefix}practice:replay"
            bind_record(checked, plan.replay.eligible, f"{replay}.eligible", REPLAY_ELIGIBILITY, "bool")
            if plan.replay.priority is not None:
                bind_record(checked, plan.replay.priority, f"{replay}.priority", REPLAY_PRIORITY, "numeric")
            if plan.replay.keep_reward_scale is not None:
                bind_record(checked, plan.replay.keep_reward_scale, f"{replay}.keep_reward_scale", REWARD_SCALE_RULE, "bool")
        if level.candidate is not None:
            bind_record(checked, level.candidate.replace, f"{prefix}candidate:replace", CANDIDATE_RULE, "bool")
        placement = level.items_appearance
        if placement is not None:
            # The spawn runtime binds no item and does not serve item-profile state.
            spawn_namespace = Namespace(variables=registry, item_profiles={}).with_function_facts(level_facts).with_functions(library)
            for index, spawn in enumerate(placement.items):
                if spawn.when is not None:
                    key = f"levels/{name}/items_appearance:items[{index}].when"
                    bind(
                        checked,
                        spawn.when,
                        key,
                        SPAWN_PREDICATE,
                        spawn_namespace,
                        ErrorCode.ITEM_SPAWN_CONDITION,
                        "bool",
                        f"Spawn condition for item {spawn.item_type!r}",
                    )
        for interaction in interaction_pipelines(name, level.affordances.affordances, raw.items, raw.actions.actions.custom_actions):
            ns = level_ns
            if not interaction.location.startswith("levels/"):
                ns = level_ns.with_function_facts(facts)
            pipeline(checked, interaction.commands, interaction.location, interaction.label, interaction.context, ns, interaction.site)
        levels[name] = MappingProxyType(checked)

    # All profile definitions are now known, regardless of file order. Only
    # reject a computed bad index when its use is unconditional.
    for table in (sites, *levels.values()):
        for key, expr in table.items():
            if key in conditional:
                continue
            try:
                indices.check(expr.ast)
            except IndexRangeError as exc:
                errors.add(f"{expr.origin.pointer}: {exc}", code=ErrorCode.EXPRESSION_INDEX_RANGE, location=expr.origin.location)

    pack_operands = _pack_operands(levels)
    errors.check_and_raise()
    validate_resolved_training(raw, levels, errors)
    errors.check_and_raise()
    validate_spawn_cycles(raw.effects, source_map, sites, indices)
    return CheckedExpressions(
        MappingProxyType(sites),
        MappingProxyType(levels),
        MappingProxyType(command_trees),
        MappingProxyType(pack_operands),
        resolve_execution_limits(raw.effects, command_trees, source_map),
    )
