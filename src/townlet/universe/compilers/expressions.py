"""Resolve the authored expression operands of declaration families before lowering."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import cast

from townlet.config.effects_config import CommandConfig, EffectScope
from townlet.config.terminals_config import TerminalConfig
from townlet.effects.compiler import authored_command_expressions, spawn_target_literal_refusal
from townlet.effects.parser import CommandParser
from townlet.effects.schema import CommandNode
from townlet.universe.compilers.effects import EFFECT_HOOKS, interaction_pipelines
from townlet.universe.compilers.terminals import lower_lethal_bounds
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError, CompilationErrorCollector
from townlet.universe.raw_configs_v21 import RawConfigsV21
from townlet.universe.source_map import SourceMap, locate
from townlet.vfs.namespace import (
    ACTION_PREDICATE,
    AGENT_EXPRESSION,
    ANY_ITEM,
    EFFECT_PIPELINE,
    GLOBAL_EXPRESSION,
    INTERACTION_PIPELINE,
    SPAWN_PREDICATE,
    TERMINAL_PREDICATE,
    TRANSITION_WRITE,
    Namespace,
    ReadContext,
    profile_read_context,
)
from townlet.vfs.schema import VariableScope
from townlet.world.expression.checked import Expr, ExpressionCheckError, Origin, check_expr
from townlet.world.expression.functions import FunctionFacts


@dataclass(frozen=True)
class CheckedExpressions:
    """Pack and per-level expression bindings keyed by authored field identity."""

    sites: Mapping[str, Expr]
    levels: Mapping[str, Mapping[str, Expr]]
    commands: Mapping[str, tuple[CommandNode, ...]]


def resolve_expressions(raw: RawConfigsV21, source_map: SourceMap | None, primary_level: str) -> CheckedExpressions:
    """Check every authored operand in the namespace that will supply its reads."""
    errors = CompilationErrorCollector(stage="Expression resolution")
    roster = raw.variables.declarations
    registry = [(v.id, v.scope, v.type, tuple(v.shape or ())) for v in roster if v.scope != VariableScope.ITEM]
    item_profiles = {profile: {v.id: v.type for v in raw.variables.for_item_profile(profile)} for profile in raw.variables.item_profiles}
    widths = {}
    for v in roster:
        if v.profile is not None:
            continue
        if v.dims is not None:
            widths[v.id] = v.dims
        elif v.shape:
            widths[v.id] = v.shape[-1]
    facts = FunctionFacts(
        aspatial=raw.stratum.stratum.substrate.type == "aspatial",
        affordances=frozenset(a.name for level in raw.levels.values() for a in level.affordances.affordances),
        deployed={name: frozenset(level.curriculum.curriculum.enabled_affordances) for name, level in raw.levels.items()},
        widths=widths,
    )

    def namespace_for(name: str, scope_facts: FunctionFacts) -> Namespace:
        return Namespace(
            variables=registry, meters=(m.name for m in raw.levels[name].bars.meters), item_profiles=item_profiles
        ).with_function_facts(scope_facts)

    pack_namespace = namespace_for(primary_level, facts)
    sites: dict[str, Expr] = {}
    levels: dict[str, Mapping[str, Expr]] = {}

    def bind(
        into: dict[str, Expr],
        text: str,
        key: str,
        context: ReadContext,
        namespace: Namespace,
        code: str,
        expected: str | None,
        owner: str | None,
    ) -> None:
        origin = source_map.lookup_origin(key) if source_map is not None else None
        if origin is None:
            origin = Origin(raw.experiment_dir, 1, 1, key)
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
        else:
            if (
                context is not TRANSITION_WRITE
                and context not in (GLOBAL_EXPRESSION, AGENT_EXPRESSION)
                and expr.rows not in {"scalar", "agent"}
            ):
                errors.add(f"{key}: {context.label} does not admit {expr.rows}-shaped values.", code=code, location=location)
                return
            if code == ErrorCode.EFFECT_SPAWN_TARGET and not expr.reads:
                errors.add(spawn_target_literal_refusal(text), code=code, location=location)
            elif expected is not None and (expr.type not in {"int", "float"} if expected == "numeric" else expr.type != expected):
                message = f"{key}: condition {text!r} is {expr.type}, not {expected}."
                if code == ErrorCode.ITEM_SPAWN_CONDITION:
                    message = f"{owner}: expression {text!r} must return {expected}, got {expr.type}."
                errors.add(message, code=code, location=location)
            elif code == ErrorCode.TERMINAL_PREDICATE and not expr.reads:
                errors.add(f"{key}: a terminal predicate must read state.", code=code, location=location)
            else:
                into[key] = expr

    parser = CommandParser()
    command_trees: dict[str, tuple[CommandNode, ...]] = {}

    def pipeline(
        into: dict[str, Expr],
        commands: Iterable[CommandConfig],
        prefix: str,
        owner: str,
        context: ReadContext,
        namespace: Namespace,
    ) -> None:
        if prefix not in command_trees:
            command_trees[prefix] = tuple(parser.parse_command(command) for command in commands)
        for index, node in enumerate(command_trees[prefix]):
            for key, text, binding in authored_command_expressions(node, f"{prefix}[{index}]", context):
                code = ErrorCode.EFFECT_COMPILE
                if key.endswith(".target"):
                    code = ErrorCode.EFFECT_SPAWN_TARGET
                bind(into, text, key, binding, namespace, code, None, owner)

    for index, v in enumerate(roster):
        if v.expression is not None:
            context = profile_read_context(v.scope)
            bind(
                sites,
                v.expression,
                f"variables:declarations[{index}].expression",
                context,
                pack_namespace,
                ErrorCode.VFS_PROFILE_COMPILE,
                None,
                f"Variable {v.id!r}",
            )

    if raw.effects is not None:
        for index, effect in enumerate(raw.effects.effect_definitions):
            context = EFFECT_PIPELINE.with_item(ANY_ITEM if effect.scope == EffectScope.ITEM else None)
            for hook in EFFECT_HOOKS:
                pipeline(
                    sites,
                    getattr(effect, hook),
                    f"effects:effect_definitions[{index}].{hook}",
                    f"Effect {effect.id!r}",
                    context,
                    pack_namespace,
                )

    for name, level in raw.levels.items():
        level_facts = replace(facts, deployed={name: facts.deployed[name]})
        level_namespace = namespace_for(name, level_facts)
        checked: dict[str, Expr] = {}
        for index, action in enumerate(raw.actions.actions.custom_actions):
            key = f"actions:custom_actions[{index}].when"
            bind(checked, action.when, key, ACTION_PREDICATE, level_namespace, ErrorCode.LEGALITY_PREDICATE, "bool", None)
            if key in checked:
                checked[f"actions:{action.name}:when"] = checked.pop(key)
            for write_index, write in enumerate(action.writes):
                for field in ("expression", "condition"):
                    text = getattr(write, field)
                    if text is not None:
                        key = f"actions:custom_actions[{index}].writes[{write_index}].{field}"
                        bind(
                            checked,
                            text,
                            key,
                            TRANSITION_WRITE,
                            level_namespace,
                            ErrorCode.VTC_WRITE_TYPE,
                            "bool" if field == "condition" else None,
                            f"Action {action.name!r}",
                        )
                        if key in checked:
                            site = f"actions:{action.name}:writes[{write_index}].{field}"
                            if site in checked:
                                errors.add(f"Duplicate action expression site {site!r}", code=ErrorCode.VTC_WRITE_TYPE, location=key)
                            checked[site] = checked.pop(key)
        for index, rule in enumerate(raw.transition_rules):
            key = f"transition_rules:transition_rules[{index}]"
            condition = cast(str | None, rule.get("condition"))
            if condition is not None:
                bind(checked, condition, f"{key}.condition", TRANSITION_WRITE, level_namespace, ErrorCode.VTC_WRITE_TYPE, "bool", None)
            for write_index, write_dict in enumerate(cast(list[dict[str, str]], rule["writes"])):
                for field in ("expression", "condition"):
                    text = write_dict.get(field)
                    if text is not None:
                        bind(
                            checked,
                            text,
                            f"{key}.writes[{write_index}].{field}",
                            TRANSITION_WRITE,
                            level_namespace,
                            ErrorCode.VTC_WRITE_TYPE,
                            "bool" if field == "condition" else None,
                            f"Transition rule {rule['id']!r}",
                        )
        conditions: Sequence[TerminalConfig] = ()
        if level.terminals is not None:
            conditions = level.terminals.terminals.conditions
        lowered = {entry.id: entry.bound for entry in lower_lethal_bounds(level.bars.meters)}
        authored = {condition.id for condition in conditions}
        prefix = f"levels/{name}/"
        for index, affordance in enumerate(level.affordances.affordances):
            bind(
                checked,
                affordance.available_when,
                f"{prefix}affordances:affordances[{index}].available_when",
                INTERACTION_PIPELINE,
                level_namespace,
                ErrorCode.LEGALITY_PREDICATE,
                "bool",
                None,
            )
        for index, terminal in enumerate(conditions):
            key = f"{prefix}terminals:conditions[{index}]"
            if terminal.id in lowered:
                errors.add(
                    f"Authored terminal {terminal.id!r} collides with a lowered lethal bound.",
                    code=ErrorCode.TERMINAL_PREDICATE,
                    location=locate(source_map, f"{key}.id"),
                )
            bind(checked, terminal.when, f"{key}.when", TERMINAL_PREDICATE, level_namespace, ErrorCode.TERMINAL_PREDICATE, "bool", None)
        reward_key = f"{prefix}drive:terminal_rewards"
        rewards = level.drive.terminal_rewards

        def refuse_reward(message: str, key: str) -> None:
            errors.add(message, code=ErrorCode.TERMINAL_REWARD, location=locate(source_map, key))

        present = "terminal_rewards" in level.drive.model_fields_set
        if present != bool(conditions) or (present and rewards is None):
            refuse_reward("drive.terminal_rewards must be a list present exactly when the level authors terminals.", reward_key)
        elif rewards is not None:
            seen: set[str] = set()
            for index, reward in enumerate(rewards):
                key = f"{reward_key}[{index}]"
                if (bound := lowered.get(reward.terminal)) is not None:
                    refuse_reward(
                        f"{reward.terminal!r}: a lethal flag ends the episode with reward 0; to pay at this bound, "
                        f'author the terminal (when: "bar.{bound.meter} {bound.operator} {bound.threshold}") and clear the flag.',
                        f"{key}.terminal",
                    )
                elif reward.terminal not in authored:
                    refuse_reward(f"Unknown authored terminal {reward.terminal!r}.", f"{key}.terminal")
                elif reward.terminal in seen:
                    refuse_reward(f"Duplicate terminal reward for {reward.terminal!r}.", f"{key}.terminal")
                seen.add(reward.terminal)
                bind(checked, reward.value, f"{key}.value", TERMINAL_PREDICATE, level_namespace, ErrorCode.TERMINAL_REWARD, "numeric", None)
            if missing := sorted(authored - seen):
                refuse_reward(f"Missing terminal rewards for {missing}.", reward_key)
        placement = level.items_appearance
        if placement is not None:
            # The spawn runtime binds no item and does not serve item-profile state.
            spawn_namespace = Namespace(
                variables=registry, meters=(meter.name for meter in level.bars.meters), item_profiles={}
            ).with_function_facts(level_facts)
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
        for interaction in interaction_pipelines(name, level.affordances.affordances, raw.items):
            ns = level_namespace
            if not interaction.location.startswith("levels/"):
                ns = level_namespace.with_function_facts(facts)
            pipeline(checked, interaction.commands, interaction.location, interaction.label, interaction.context, ns)
        levels[name] = MappingProxyType(checked)

    # Several levels can surface the same pack-scoped refusal at the same origin.
    if errors.issues:
        raise CompilationError(errors.stage, dict.fromkeys(errors.issues))
    return CheckedExpressions(MappingProxyType(sites), MappingProxyType(levels), MappingProxyType(command_trees))
