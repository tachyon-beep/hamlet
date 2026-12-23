"""Explain the effective choices in a compiled level without reading a live pack."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any, TypedDict

from townlet.config.functions_config import CallStatement, ReturnStatement
from townlet.config.items_config import ItemAppearanceRuleConfig, NormalSchedule, PoissonSchedule, RandomItemPlacement
from townlet.config.measures_config import FinalVariable
from townlet.effects.schema import CommandNode, CommandType
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compilers.functions import pack_functions, pack_programs
from townlet.universe.compilers.practice import ReadingSite, SettingReader, setting_readers, stage_openings
from townlet.universe.families import PACK_FUNCTIONS
from townlet.universe.source_map import SourceMap, locate, variable_location_key
from townlet.vfs.functions import FunctionLibrary, FunctionProgram
from townlet.vfs.namespace import expression_sources
from townlet.vfs.profiles import CompiledVariable
from townlet.world.expression.ast_nodes import ASTNode, Variable, read_paths, walk_nodes
from townlet.world.expression.checked import Origin, parse_expr, written_form
from townlet.world.expression.references import ITEM_ROOT
from townlet.world.expression.sharing import written_out


def _origin(sources: SourceMap, key: str) -> dict[str, Any]:
    """Map an effective member to its original file, list index and ordering evidence."""
    origin = sources.lookup_origin(key)
    if origin is None:
        raise ValueError(f"Missing declaration origin for {key}")
    result: dict[str, Any] = {"location": origin.location, "column": origin.column, "pointer": origin.pointer}
    if position := sources.fragment_order.get(key):
        result.update(fragment_order=position[0], order_location=position[1].location)
    return result


def _actions(compiled: CompiledUniverse, level: CompiledUniverse.LevelMetadata, sources: SourceMap) -> list[dict[str, Any]]:
    custom = {action.name: (i, action) for i, action in enumerate(compiled.actions.actions.custom_actions)}
    items = compiled.items_catalog
    item_actions = {}
    if items is not None:
        item_actions = {action.name: (i, action) for i, action in enumerate(items.actions)}
    metadata = level.action_metadata
    movement = level.transition_schedule.movement_program
    rows = []
    for action in metadata.actions:
        key = "stratum:substrate"
        row: dict[str, Any] = {
            "id": action.id,
            "name": action.name,
            "label": metadata.labels[action.id],
            "type": action.type,
            "source": action.source,
            "enabled": action.enabled,
            "delta": action.movement_delta,
            "description": action.description,
            "move": None if movement is None else movement.move.names[action.id],
            "after_move": None if movement is None else movement.after_move.names[action.id],
        }
        if action.source == "custom":
            index, declared = custom[action.name]
            key = f"actions:custom_actions[{index}]"
            row["declaration"] = declared.model_dump(mode="json")
        elif action.source == "item":
            index, selector = item_actions[action.name]
            key = f"items:actions[{index}]"
            row["declaration"] = selector.model_dump(mode="json")
        row["origin"] = _origin(sources, key)
        rows.append(row)
    return rows


def _sampled_variables(compiled: CompiledUniverse) -> Iterator[dict[str, str]]:
    profiles = compiled.compiled_vfs_profiles
    if profiles is None:
        return
    for scope, profile in (("global", profiles.global_profile), ("agent", profiles.agent_profile)):
        if profile is None:
            continue
        for var in profile.variables:
            if (site := var.sample_site) is not None:
                yield {"name": var.name, "scope": scope, "site": site}


def _rule_writes(level: CompiledUniverse.LevelMetadata, sources: SourceMap) -> Iterator[dict[str, Any]]:
    declared = level.rules
    if declared is None:
        return
    # A pack default keeps its original positions even when inherited by several levels.
    family = f"levels/{level.level_name}/rules"
    if sources.exact(family) == sources.exact("rules"):
        family = "rules"
    for rule in level.transition_schedule.transition_rule_program.rules:
        i, j = rule.source_index
        parent = declared.rules[i]
        write = parent.writes[j]
        key = f"{family}:rules[{i}]"
        if write.priority is not None:
            priority_from = "write"
        elif parent.priority is not None:
            priority_from = "rule priority + write index"
        else:
            priority_from = "rule index + write index"
        yield {
            "rule": rule.rule_id,
            "target": rule.variable_id,
            "phase": rule.phase,
            "phase_from": "rule" if write.phase is None else "write",
            "priority": rule.priority,
            "priority_from": priority_from,
            "composition": rule.composition,
            "condition": rule.condition,
            "rule_condition_draws": (
                {"site": rule.rule_condition_site, "calls": rule.rule_condition_draws, "scope": rule.target_scope.value}
                if rule.rule_condition_draws
                else None
            ),
            "expression": rule.expression,
            "label": rule.telemetry_label,
            "rule_origin": _origin(sources, key),
            "origin": _origin(sources, f"{key}.writes[{j}]"),
        }


def _computed(compiled: CompiledUniverse) -> list[CompiledVariable]:
    """Each computed world or agent variable."""
    profiles = compiled.compiled_vfs_profiles
    if profiles is None:
        return []
    return [
        variable
        for profile in (profiles.global_profile, profiles.agent_profile)
        if profile is not None
        for variable in profile.variables
        if variable.ast is not None
    ]


def _formulas(compiled: CompiledUniverse) -> dict[str, ASTNode]:
    """Each computed world or agent variable's checked formula, with what its function calls read."""
    return {variable.name: variable.ast for variable in _computed(compiled) if variable.ast is not None}


def _movement_sites(compiled: CompiledUniverse, level: CompiledUniverse.LevelMetadata, sources: SourceMap) -> Iterator[ReadingSite]:
    """Each statement that an attached function runs, in its own body or a helper's.

    The compiled steps hold every named formula written out, so the names come from the body. The steps still
    decide what counts: a value that nothing uses is not in them.
    """
    program = level.transition_schedule.movement_program
    config, library = PACK_FUNCTIONS.read(compiled.family_values), _library(compiled, sources)
    if program is None or config is None or library is None or level.practice_program is None:
        return
    settings = {setting.variable for setting in level.practice_program.settings}
    declared = {function.name: (index, function) for index, function in enumerate(config.functions)}
    attached = {name: lowered for hook in (program.move, program.after_move) for _, name, lowered in hook.attached()}
    for name, lowered in attached.items():
        if not settings & lowered.reads:
            continue
        for function in (name, *_callees(library, name)):
            index, body = declared[function][0], declared[function][1].body
            for row, statement in enumerate(body):
                if isinstance(statement, CallStatement):
                    field, text = "call", statement.call
                elif isinstance(statement, ReturnStatement):
                    field, text = "return", statement.result
                else:
                    field, text = "value", statement.value
                key = f"functions:functions[{index}].body[{row}].{field}"
                # No parameter or local may take a variable's name, so every variable found here is read here.
                reads = read_paths(parse_expr(text, Origin.synthetic(key, key)))
                yield ReadingSite(key, f"movement function {name}", reads, locate(sources, key), name)


def practice_readers(compiled: CompiledUniverse, level: CompiledUniverse.LevelMetadata) -> tuple[SettingReader, ...]:
    """Everything in the level that reads a practice setting, whichever declaration owns it. Empty without a plan."""
    program, sources = level.practice_program, compiled.source_map
    if program is None:
        return ()
    checked = {**compiled.effect_expressions, **level.level_expressions}
    sites = [ReadingSite.of_expression(key, expr, expr.origin.location) for key, expr in checked.items()]
    for expr in level.reward_program.world_expressions:
        key = expr.origin.pointer
        sites.append(ReadingSite.of_expression(key, expr, locate(sources, key)))
    if level.measures is not None:
        for name, measure in level.measures.measures.items():
            if isinstance(measure.source, FinalVariable):
                field = f"measures:{name}.source.variable"
                key = f"levels/{level.level_name}/{field}"
                sites.append(ReadingSite(key, field, frozenset({measure.source.variable}), locate(sources, key), None))
    sites.extend(_movement_sites(compiled, level, sources))
    return tuple(setting_readers(program, compiled.declared_variables, _formulas(compiled), sites, sources))


def _practice(compiled: CompiledUniverse, level: CompiledUniverse.LevelMetadata, sources: SourceMap) -> dict[str, Any] | None:
    """The stages, what each one opens, and everything a setting can reach."""
    plan, program = level.practice, level.practice_program
    if plan is None or program is None:
        return None
    prefix = f"levels/{level.level_name}/"
    names = program.stage_names
    deployed = set(level.settings.enabled_affordances)
    checked = level.level_expressions
    gates = {}
    for index, affordance in enumerate(level.affordances.affordances):
        if affordance.name in deployed:
            gates[affordance.name] = checked[f"{prefix}affordances:affordances[{index}].available_when"]
            gates[f"{affordance.name} requires"] = checked[f"{prefix}affordances:affordances[{index}].requires"]
    for action in level.runtime_action_space.actions:
        if action.enabled and action.source == "custom":
            gates[f"action {action.name}"] = checked[f"actions:{action.name}:when"]
    openings = stage_openings(program, _formulas(compiled), gates)
    return {
        "hash": level.practice_hash,
        "origin": _origin(sources, f"{prefix}practice"),
        "initial": plan.initial,
        "window": plan.window.model_dump(mode="json"),
        "evidence": level.settings.progress_measure,
        "stages": [
            {
                "name": name,
                "set": {setting.variable: setting.values[stage] for setting in program.settings},
                "opens": [gate for gate, states in openings.items() if states[stage] is True],
                "closes": [gate for gate, states in openings.items() if states[stage] is False],
                "undecided": [gate for gate, states in openings.items() if states[stage] is None],
                "samples_from": [other for other, eligible in zip(names, program.eligibility[stage], strict=True) if eligible],
                "origin": _origin(sources, f"{prefix}practice:stages[{stage}]"),
            }
            for stage, name in enumerate(names)
        ],
        "transitions": [
            {"from": names[entry.source], "to": names[entry.target], "order": entry.order, "when": entry.when, "location": entry.location}
            for entry in program.transitions
        ],
        "replay": plan.replay.model_dump(mode="json"),
        "readers": [
            {"setting": entry.setting, "via": list(entry.via), "reader": entry.reader, "location": entry.location}
            for entry in practice_readers(compiled, level)
        ],
    }


def _candidate(level: CompiledUniverse.LevelMetadata, sources: SourceMap) -> dict[str, Any] | None:
    if level.candidate is None:
        return None
    return {
        "hash": level.candidate_hash,
        **level.candidate.model_dump(mode="json"),
        "origin": _origin(sources, f"levels/{level.level_name}/candidate"),
    }


def _formula(ast: ASTNode) -> str:
    text = written_out(ast)
    return written_form(ast) if text is None else text


def program_steps(program: FunctionProgram) -> list[dict[str, Any]]:
    """The flattened work, with the line of each function it came from. ``$n`` is slot n, arguments first."""
    steps: list[dict[str, Any]] = []
    for step in program.steps:
        target = step.write
        if target is None:
            target = f"${step.slot}"
        steps.append({"set": target, "value": _formula(step.value), "location": step.origin.location})
    if program.result is not None:
        steps.append(
            {
                "set": "return",
                "value": _formula(program.result),
                "location": program.result_origin.location if program.result_origin else None,
            }
        )
    return steps


def _library(compiled: CompiledUniverse, sources: SourceMap) -> FunctionLibrary | None:
    return pack_functions(compiled.family_values, sources, Path(".") if compiled.experiment_dir is None else compiled.experiment_dir)


def _callees(library: FunctionLibrary, name: str) -> list[str]:
    """Every function that ``name`` calls, through its helpers too, each once."""
    found = dict.fromkeys(library.functions[name].calls)
    for inner in tuple(found):
        found.update(dict.fromkeys(_callees(library, inner)))
    return list(found)


def _movement(compiled: CompiledUniverse, level: CompiledUniverse.LevelMetadata, sources: SourceMap) -> dict[str, Any] | None:
    """What each attached function does for this level. An action row names the functions it attaches."""
    program = level.transition_schedule.movement_program
    library = _library(compiled, sources)
    if program is None or library is None:
        return None

    attached = {name: lowered for hook in (program.move, program.after_move) for _, name, lowered in hook.attached()}
    return {
        "hash": level.movement_hash,
        "origin": _origin(sources, f"levels/{level.level_name}/movement"),
        "functions": {
            name: {
                "location": library.functions[name].origin.location,
                "returns_input": lowered.returned_input is not None,
                "calls": {callee: library.functions[callee].origin.location for callee in _callees(library, name)},
                "reads": sorted(lowered.reads),
                "writes": sorted(lowered.writes),
                "steps": program_steps(lowered),
            }
            for name, lowered in attached.items()
        },
    }


def function_calls(compiled: CompiledUniverse, level: CompiledUniverse.LevelMetadata) -> dict[str, tuple[str, str]]:
    """By site, what each expression that calls a function of the pack stands for, and its line."""
    sources = compiled.source_map
    library = _library(compiled, sources)
    if library is None:
        return {}
    called = {**compiled.effect_expressions, **level.level_expressions}
    texts = {key: (expr.written_as, expr.origin.location) for key, expr in called.items() if expr.written_as is not None}
    # The reward program lowers its terms, so it records what each one stands for beside them.
    texts.update({key: (text, _origin(sources, key)["location"]) for key, text in level.reward_program.written_as.items()})
    for variable in _computed(compiled):
        key = f"{variable_location_key(None, variable.name)}:expression"
        assert variable.expression is not None and variable.ast is not None
        # The checked formula alone cannot say: a function that hands back an argument leaves no trace in it.
        if library.called_in(parse_expr(variable.expression, Origin.synthetic(key, key))):
            texts[key] = written_form(variable.ast), _origin(sources, key)["location"]
    return texts


def _functions(compiled: CompiledUniverse, level: CompiledUniverse.LevelMetadata, sources: SourceMap) -> dict[str, Any] | None:
    """Each declared function with its expansion, and what each calling expression became."""
    values = compiled.family_values
    config = PACK_FUNCTIONS.read(values)
    library = _library(compiled, sources)
    if config is None or library is None:
        return None
    profiles = compiled.compiled_vfs_profiles
    computed = expression_sources(() if profiles is None else (profiles.global_profile, profiles.agent_profile))
    programs = pack_programs(library, computed)
    declared = []
    for index, name in enumerate(row.name for row in config.functions):
        function = library.functions[name]
        declared.append(
            {
                "name": name,
                "parameters": dict(function.parameters),
                "returns": function.returns,
                "calls": list(function.calls),
                "reads": sorted(function.reads),
                "writes": {variable: list(path) for variable, path in function.writes.items()},
                "expansion": None if function.result is None else written_form(function.result),
                "steps": program_steps(programs[name]) if name in programs else [],
                "origin": _origin(sources, f"functions:functions[{index}]"),
            }
        )
    return {
        "declared": declared,
        "calls": [
            {"site": site, "expansion": text, "location": location}
            for site, (text, location) in sorted(function_calls(compiled, level).items())
        ],
    }


def _places_at_random(commands: Iterable[CommandNode]) -> bool:
    return any(command.position == "random" or any(map(_places_at_random, command.nested_lists())) for command in commands)


def _item_sequence(compiled: CompiledUniverse, level: CompiledUniverse.LevelMetadata, sources: SourceMap) -> dict[str, Any] | None:
    """What can draw from the one random sequence that a world's items share. None if the level has neither rule nor command for it.

    As in ``possible_writers``, conditions are not evaluated, so a listed command may never run.
    """
    # A place in a world without space has no coordinate to draw.
    spatial = compiled.metadata.position_dim > 0
    found: list[tuple[str, str, list[str], str]] = []
    rules: list[ItemAppearanceRuleConfig] = []
    if level.spawn_program is not None:
        rules = level.spawn_program.items
    for i, rule in enumerate(rules):
        draws = []
        if spatial and isinstance(rule.placement, RandomItemPlacement) and (rule.spawn_count or rule.schedule is not None):
            draws.append("places")
        if isinstance(rule.schedule, NormalSchedule):
            draws.append("replacement delays")
        elif isinstance(rule.schedule, PoissonSchedule):
            draws.append("replacement chances")
        if draws:
            found.append(("rule", rule.item_type, draws, f"levels/{level.level_name}/items_appearance:items[{i}]"))

    programs: list[tuple[str, str, Iterable[Iterable[CommandNode]], str]] = []
    # The compiler refuses a random place in an action or an affordance, which name nothing to place it from.
    if level.interactions.items is not None:
        for i, item in enumerate(level.interactions.items.item_types):
            programs.append(("item", item.id, item.programs.values(), f"items:item_types[{i}]"))
    if (catalog := compiled.compiled_effect_catalog) is not None:
        for i, effect in enumerate(catalog.effects.values()):
            hooks = [effect.on_spawn, effect.on_tick, effect.on_despawn, effect.on_interrupt]
            programs.append(("effect", effect.id, hooks, f"effects:effect_definitions[{i}]"))
    if spatial:
        found.extend((kind, name, ["places"], key) for kind, name, lists, key in programs if any(map(_places_at_random, lists)))
    if not rules and not found:
        return None
    return {
        "scope": "world",
        "draws": [{"kind": kind, "name": name, "draws": draws, "origin": _origin(sources, key)} for kind, name, draws, key in found],
    }


def execution_summary(compiled: CompiledUniverse, name: str) -> dict[str, Any]:
    """Use the same resolved bindings for artifact inspection and trainer preflight."""
    level = compiled.get_level(name)
    sources = compiled.source_map
    prefix = f"levels/{name}/"
    selection = "inherited"
    pack = compiled.pack_brain
    if pack is None:
        selection = "level"
    elif level.brain_replaced:
        selection = "replacement"
    brain = level.brain
    settings = level.settings
    run = level.run.identity
    origins = {key: _origin(sources, f"{prefix}run:identity.{key}") for key in ("seed", "worlds", "episodes")}
    origins["time_limit"] = _origin(sources, f"{prefix}level:episode.time_limit")
    deployed = set(settings.enabled_affordances)
    return {
        "brain": {
            "selection": selection,
            "pack": (
                None
                if pack is None
                else {"hash": compiled.pack_brain_hash, "declaration": pack.model_dump(mode="json"), "origin": _origin(sources, "brain")}
            ),
            "selected": {
                "hash": level.brain_hash,
                "declaration": brain.model_dump(mode="json"),
                "origin": _origin(sources, f"{prefix}brain"),
            },
            "identity_only": (
                ["head.activation", "head.layer_norm", "head.dropout"] if brain.head.type == "q" and not brain.head.hidden else []
            ),
        },
        "run": {
            "seed": run.seed,
            "worlds": run.worlds,
            "episodes": run.episodes,
            "time_limit": settings.episode.time_limit,
            "hash": level.run_hash,
            "resume_hash": compiled.resume_hash_for_level(name),
            "origins": origins,
        },
        "clock": {"tick_dtype": "int64", "day_length": settings.day_length},
        "functions": _functions(compiled, level, sources),
        "movement": _movement(compiled, level, sources),
        "practice": _practice(compiled, level, sources),
        "candidate": _candidate(level, sources),
        "execution_limits": (
            None
            if level.execution_limits is None
            else {limit.name: {"value": limit.value, "origin": limit.declared_at} for limit in level.execution_limits}
        ),
        "actions": _actions(compiled, level, sources),
        "enabled_actions_origin": _origin(sources, f"{prefix}level:enabled_actions.custom"),
        "phase_order": list(level.transition_schedule.phase_graph.ordered_phases),
        "sampled_variables": list(_sampled_variables(compiled)),
        "item_sequence": _item_sequence(compiled, level, sources),
        "rule_writes": list(_rule_writes(level, sources)),
        "affordance_order": [
            {
                "name": entry.name,
                "deployed": entry.name in deployed,
                "interaction_type": entry.interaction_type,
                "duration_ticks": entry.duration_ticks,
                "available_when": entry.available_when,
                "requires": entry.requires,
                "origin": _origin(sources, f"{prefix}affordances:affordances[{i}]"),
            }
            for i, entry in enumerate(level.affordances.affordances)
        ],
    }


def _location(origin: dict[str, Any]) -> str:
    where = origin["location"]
    if origin["column"] is not None:
        where += f":{origin['column']}"
    if "fragment_order" in origin:
        where += f" (order {origin['fragment_order']} from {origin['order_location']})"
    return str(where)


def _count(value: int, unit: str) -> str:
    return f"{value} {unit}{'' if value == 1 else 's'}"


def execution_limit_lines(limits: dict[str, Any] | None) -> Iterator[str]:
    """What one world may run before its step fails, each with the line that sets it."""
    if limits is None:
        yield "Execution limits: none declared, and the pack runs no command"
        return
    yield "Execution limits for each world"
    for name, limit in limits.items():
        yield f"  {name} {limit['value']} at {limit['origin']}"


def _practice_lines(practice: dict[str, Any]) -> Iterator[str]:
    window = practice["window"]
    yield (
        f"Practice starts at {practice['initial']} and moves on {practice['evidence']}, last {_count(window['size'], 'sample')} "
        f"({window['on_change']} on a change of stage) at {_location(practice['origin'])}"
    )
    for stage in practice["stages"]:
        effects = [f"{name} {', '.join(stage[key])}" for key, name in (("opens", "opens"), ("closes", "closes")) if stage[key]]
        if stage["undecided"]:
            effects.append(f"leaves {', '.join(stage['undecided'])} to the rest of the condition")
        effects.append(f"learns from examples of {', '.join(stage['samples_from']) or 'no stage'}")
        values = ", ".join(f"{name} = {value}" for name, value in stage["set"].items())
        yield f"  Stage {stage['name']} ({values}) {'; '.join(effects)} at {_location(stage['origin'])}"
    for entry in practice["transitions"]:
        yield f"  {entry['from']} → {entry['to']} (order {entry['order']}) when {entry['when']} at {entry['location']}"
    replay = practice["replay"]
    if replay["priority"] is not None:
        yield f"  Priorities after a change: {replay['priority']}"
    if replay["keep_reward_scale"] is not None:
        yield f"  Reward scale kept when {replay['keep_reward_scale']}"
    for entry in practice["readers"]:
        route = " → ".join((entry["setting"], *entry["via"]))
        yield f"  {route} is read by {entry['reader']} at {entry['location']}"


def _function_lines(functions: dict[str, Any]) -> Iterator[str]:
    yield "Functions"
    for row in functions["declared"]:
        signature = ", ".join(f"{name}: {kind}" for name, kind in row["parameters"].items())
        result = "nothing"
        if row["returns"] is not None:
            result = row["returns"]
        yield f"  {row['name']}({signature}) → {result} at {_location(row['origin'])}"
        if row["expansion"] is not None:
            yield f"    means {row['expansion']}"
        for variable, path in row["writes"].items():
            yield f"    writes {variable} by {' → '.join(path)}"
        for step in row["steps"]:
            yield f"    {step['set']} = {step['value']}{'' if step['location'] is None else ' at ' + step['location']}"
    for call in functions["calls"]:
        yield f"  {call['site']} means {call['expansion']} at {call['location']}"


def _movement_lines(movement: dict[str, Any], actions: list[dict[str, Any]]) -> Iterator[str]:
    yield f"Movement at {_location(movement['origin'])}"
    groups: defaultdict[tuple[str, str | None], list[str]] = defaultdict(list)
    for action in actions:
        groups[action["move"], action["after_move"]].append(action["name"])
    for (move, after), names in groups.items():
        then = "nothing runs after"
        if after is not None:
            then = f"{after} runs after"
        yield f"  {', '.join(names)}: {move} decides the move, {then}"
    for name, function in movement["functions"].items():
        if function["returns_input"]:
            yield f"  {name} returns the move it is given and is never run, at {function['location']}"
            continue
        yield f"  {name} at {function['location']}"
        for callee, location in function["calls"].items():
            yield f"    calls {callee} at {location}"
        for verb in ("reads", "writes"):
            if function[verb]:
                yield f"    {verb} {', '.join(function[verb])}"
        for step in function["steps"]:
            yield f"    {step['set']} = {step['value']} at {step['location']}"


def execution_lines(summary: dict[str, Any]) -> Iterator[str]:
    """Render the choices in execution order. JSON retains the full declarations."""
    brain = summary["brain"]
    for label, config in (("Pack brain", brain["pack"]), (f"Selected brain ({brain['selection']})", brain["selected"])):
        if config is not None:
            data = config["declaration"]
            encoder = data["encoder"]
            model = encoder["type"]
            if "hidden" in encoder:
                model += f" {encoder['hidden']}"
            slots = f"{model}, {data['memory']['type']}, {data['head']['type']}"
            yield f"{label} {config['hash'][:16]} ({slots}) at {_location(config['origin'])}"
    if brain["identity_only"]:
        yield f"No hidden Q layers. Identity only: {', '.join(brain['identity_only'])}."
    run = summary["run"]
    yield (
        f"Declared seed {run['seed']}, {_count(run['worlds'], 'world')}, {_count(run['episodes'], 'episode')}, "
        f"{_count(run['time_limit'], 'tick')} per episode"
    )
    yield f"  Run {run['hash'][:16]}, resume {run['resume_hash'][:16]}"
    yield "  " + ", ".join(f"{name} at {_location(origin)}" for name, origin in run["origins"].items())
    clock = summary["clock"]
    period = clock["day_length"]
    yield f"Decision clock uses {clock['tick_dtype']} ticks, " + ("no calendar" if period is None else f"{_count(period, 'tick')} per day")
    yield from execution_limit_lines(summary["execution_limits"])
    if summary["functions"] is not None:
        yield from _function_lines(summary["functions"])
    if summary["practice"] is not None:
        yield from _practice_lines(summary["practice"])
    if (candidate := summary["candidate"]) is not None:
        yield (
            f"Training candidate scored on {candidate['measure']} every {_count(candidate['every'], 'accepted batch')} "
            f"with at least {_count(candidate['min_samples'], 'sample')}, compared within one {candidate['compare_within']}, "
            f"replaced when {candidate['replace']} at {_location(candidate['origin'])}"
        )
    yield f"Action slots (selection at {_location(summary['enabled_actions_origin'])})"
    for action in summary["actions"]:
        name = action["name"]
        if action["delta"] is not None:
            name += f" {action['delta']}"
        meaning = ""
        if action["source"] == "custom":
            declared = action["declaration"]
            commands = _count(len(declared["commands"]), "command")
            writes = _count(len(declared["writes"]), "write")
            meaning = f" when {declared['when']} ({commands}, {writes})"
        elif action["source"] == "item":
            selector = action["declaration"]
            meaning = f" run {selector['run']} where {selector['where']}"
        slot = f"{action['id']} {name} ({'enabled' if action['enabled'] else 'disabled'}, {action['source']}, {action['type']})"
        yield f"  {slot}{meaning} at {_location(action['origin'])}"
    if summary["movement"] is not None:
        yield from _movement_lines(summary["movement"], summary["actions"])
    if summary["affordance_order"]:
        yield "Interaction order"
        for entry in summary["affordance_order"]:
            duration = entry["interaction_type"]
            if entry["duration_ticks"] is not None:
                duration += f" over {_count(entry['duration_ticks'], 'tick')}"
            yield (
                f"  {entry['name']}{'' if entry['deployed'] else ' (undeployed)'} at {_location(entry['origin'])} "
                f"({duration}, available_when {entry['available_when']}, requires {entry['requires']})"
            )
    if summary["sampled_variables"]:
        yield "Named samples reused by readers"
        for sample in summary["sampled_variables"]:
            yield f"  {sample['site']} ({sample['scope']})"
    if (sequence := summary["item_sequence"]) is not None:
        shared = f"Item placement and timing share one random sequence in each {sequence['scope']}"
        if sequence["draws"]:
            yield f"{shared}, so one more draw changes the later ones"
        else:
            yield f"{shared}. Nothing in this level draws from it."
        for row in sequence["draws"]:
            yield f"  {row['kind']} {row['name']} draws {' and '.join(row['draws'])} at {_location(row['origin'])}"
    yield "Phases in order: " + " → ".join(summary["phase_order"])
    for write in summary["rule_writes"]:
        condition = ""
        if write["condition"] is not None:
            condition = f" when {write['condition']}"
        if draws := write["rule_condition_draws"]:
            condition += f" sharing {draws['site']} ({_count(draws['calls'], 'draw')} per {draws['scope']} row)"
        yield (
            f"  {write['phase']} priority {write['priority']} ({write['priority_from']}) "
            f"{write['rule']} → {write['target']} ({write['composition']} {write['expression']}){condition} "
            f"at {_location(write['origin'])} from {_location(write['rule_origin'])}"
        )


class PossibleWriter(TypedDict):
    """One declared way a variable can change. It says nothing about any tick that ran."""

    variable: str
    writer: str
    kind: str
    #: The variables that the declared change reads, in its value or in a condition on it.
    reads: list[str]


def _command_writes(
    nodes: Iterable[CommandNode], gates: frozenset[str], bound: Mapping[str, frozenset[str]]
) -> Iterator[tuple[str, frozenset[str]]]:
    """Every variable a command list can write, with what the value and each condition around it read.

    ``bound`` holds what each ``let`` name in reach was worked out from.
    """
    bound = dict(bound)

    def reads(*asts: ASTNode | None) -> frozenset[str]:
        names = frozenset[str]().union(*(read_paths(ast) for ast in asts if ast is not None))
        return gates.union(*(bound[name] if name in bound else {name} for name in names))

    for node in nodes:
        if node.path is not None and node.type is CommandType.MODIFY:
            yield node.path, reads(node.value_ast)
        if node.path is not None and node.type is CommandType.LET:
            bound[node.path] = reads(node.value_ast)
        if node.sample_store_path is not None and node.type is CommandType.SAMPLE:
            yield node.sample_store_path, reads(*(node.sample_param_asts or {}).values())
        within = reads(node.condition_ast, node.collection_ast, node.switch_ast, node.delay_ticks_ast)
        if node.collection is not None:
            within |= {node.collection}
        nested = [node.then_commands, node.else_commands, node.body, node.parallel_commands, node.delay_commands]
        for commands in nested:
            yield from _command_writes(commands, within, bound)
        # A case is reached only after the ones before it did not match.
        for when, commands in node.case_asts or ():
            within |= reads(when)
            yield from _command_writes(commands, within, bound)
        yield from _command_writes(node.default_commands, within, bound)


def possible_writers(compiled: CompiledUniverse, name: str) -> list[PossibleWriter]:
    """What the selected level's declarations could change, one row per variable and writer.

    ``kind`` names the declaration: ``action``, ``function`` (one an action attaches under
    ``movement``), ``affordance``, ``rule``, ``effect``, ``item``
    (an item type's programs), ``sample`` (the variable is drawn) or ``formula`` (``writer`` is a
    name the variable's own expression reads). Actions the level disables and affordances it does
    not deploy are left out. Conditions are not evaluated, so a listed writer may never fire.
    A write through a bound item keeps its authored ``item.<name>`` spelling.

    ``reads`` comes from the checked expressions: the value written, the conditions on that write and
    on its writer, and the functions they call. A variable worked out from others is listed with those.
    Names that a program binds for itself, such as a ``let`` or an effect's ``intensity``, are left out.
    """
    level = compiled.get_level(name)
    enabled = {action.name for action in level.action_metadata.actions if action.enabled}
    deployed = set(level.settings.enabled_affordances)
    schedule, checked = level.transition_schedule, level.level_expressions
    formulas = {variable: read_paths(ast) for variable, ast in _formulas(compiled).items()}
    found: defaultdict[tuple[str, str, str], set[str]] = defaultdict(set)

    def add(writes: Iterable[tuple[str, Iterable[str]]], writer: str, kind: str) -> None:
        for variable, reads in writes:
            found[variable, writer, kind].update(reads)

    def gate(*keys: str) -> frozenset[str]:
        return frozenset[str]().union(*(read_paths(checked[key].ast) for key in keys if key in checked))

    for write in schedule.action_write_program.writes:
        if write.action_name in enabled:
            reads = read_paths(write.authored_expression.ast) | gate(f"actions:{write.action_name}:when")
            if write.authored_condition_ast is not None:
                reads |= read_paths(write.authored_condition_ast)
            add([(write.variable_id, reads)], write.action_name, "action")
    for action, commands in level.interactions.custom_actions.items():
        if action in enabled:
            add(_command_writes(commands, gate(f"actions:{action}:when"), {}), action, "action")
    for index, affordance in enumerate(level.affordances.affordances):
        if affordance.name in deployed:
            key = f"levels/{name}/affordances:affordances[{index}]"
            gates = gate(f"{key}.available_when", f"{key}.requires")
            program = level.interactions.affordances[affordance.name]
            for stage in (program.on_start, program.per_tick, program.on_completion):
                add(_command_writes(stage, gates, {}), affordance.name, "affordance")
    if (movement := schedule.movement_program) is not None:
        names = [action.name for action in level.action_metadata.actions]
        for hook in (movement.move, movement.after_move):
            for number, function, lowered in hook.attached():
                if names[number] in enabled:
                    add(lowered.write_reads.items(), function, "function")
    for rule in schedule.transition_rule_program.rules:
        reads = read_paths(rule.authored_expression.ast)
        if rule.authored_condition_ast is not None:
            reads |= read_paths(rule.authored_condition_ast)
        add([(rule.variable_id, reads)], rule.rule_id, "rule")
    if (catalog := compiled.compiled_effect_catalog) is not None:
        for effect in catalog.effects.values():
            for stage in (effect.on_spawn, effect.on_tick, effect.on_despawn, effect.on_interrupt):
                add(_command_writes(stage, frozenset(), {}), effect.id, "effect")
    if (items := level.interactions.items) is not None:
        for item in items.item_types:
            for label, stage in item.programs.items():
                gates = frozenset[str]().union(*(read_paths(action.where.ast) for action in items.actions if action.run == label))
                add(_command_writes(stage, gates, {}), item.id, "item")
    if (profiles := compiled.compiled_vfs_profiles) is not None:
        for profile in (profiles.global_profile, profiles.agent_profile):
            if profile is None:
                continue
            for variable in profile.variables:
                if variable.sample_site is not None:
                    reads = frozenset()
                    if variable.name in formulas:
                        reads = formulas[variable.name]
                    add([(variable.name, reads)], variable.sample_site, "sample")
                if variable.ast is not None:
                    for node in walk_nodes((variable.ast,)):
                        if isinstance(node, Variable):
                            add([(variable.name, {node.name})], node.name, "formula")

    declared = {variable.id for variable in level.vfs_variables}

    def through_formulas(reads: set[str]) -> list[str]:
        reached, pending = set(reads), list(reads)
        while pending:
            if (read := pending.pop()) in formulas:
                pending.extend(formulas[read] - reached)
                reached |= formulas[read]
        return sorted(read for read in reached if read in declared or read.startswith(f"{ITEM_ROOT}."))

    return [
        {"variable": variable, "writer": writer, "kind": kind, "reads": through_formulas(reads)}
        for (variable, writer, kind), reads in found.items()
    ]
