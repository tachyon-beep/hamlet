"""Check a practice plan and a candidate rule against the declarations they depend on."""

from __future__ import annotations

from collections.abc import Mapping

from townlet.universe.compilers.practice import practice_setting_problem, setting_value_problem
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationErrorCollector
from townlet.universe.parsed_pack import ParsedLevel, ParsedPack
from townlet.universe.source_map import SourceMap, locate
from townlet.vfs.schema import VariableScope


def practice_setting_sites(raw: ParsedPack, level_name: str | None) -> Mapping[str, str]:
    """Each practice setting's source key. ``level_name`` None covers every level, for a writer they all share."""
    sites: dict[str, str] = {}
    for name, level in raw.levels.items():
        if level.practice is not None and level_name in (None, name):
            for setting in level.practice.stages[0].settings:
                if setting not in sites:
                    sites[setting] = f"levels/{name}/practice:stages[0].set.{setting}"
    return sites


def _replay_decision(
    level: ParsedLevel, source_map: SourceMap | None, errors: CompilationErrorCollector, *, field: str, formula: str | None, needed: bool
) -> None:
    learner = f"levels/{level.name}/learner"
    kind: str
    if field == "priority":
        kind = level.learner.replay.type
        at = f"learner.replay.type ({kind}) at {locate(source_map, f'{learner}:replay.type')}"
        missing = f"{at} samples by priority, so the plan must say what a new stage does to them. Write 'priority' to keep them"
        useless = f"{at} has no priorities, so this rule could never act. Write null"
    else:
        kind = level.learner.reward_transform.type
        at = f"learner.reward_transform.type ({kind}) at {locate(source_map, f'{learner}:reward_transform.type')}"
        missing = f"{at} divides rewards by a running scale, so the plan must say whether a new stage keeps it. Write 'true' to keep it"
        useless = f"{at} has no running scale, so this rule could never act. Write null"
    if needed == (formula is not None):
        return
    errors.add(
        f"Level '{level.name}': replay.{field}: {missing if needed else useless}.",
        code=ErrorCode.PRACTICE,
        location=locate(source_map, f"levels/{level.name}/practice:replay.{field}"),
    )


def validate_practice(raw: ParsedPack, source_map: SourceMap | None, errors: CompilationErrorCollector) -> None:
    """Refuse a plan or rule the level cannot carry out. This also runs when an artifact is loaded."""
    variables = {variable.id: variable for variable in raw.variables.declarations if variable.scope != VariableScope.ITEM}
    for level in raw.levels.values():
        prefix = f"levels/{level.name}"
        candidate = level.candidate
        declared: list[str] = []
        if level.measures is not None:
            declared = sorted(level.measures.measures)
        if candidate is not None and candidate.measure not in declared:
            errors.add(
                f"Level '{level.name}': candidate.measure '{candidate.measure}' must name a declared measure on this level "
                f"(declared: {declared}).",
                code=ErrorCode.CANDIDATE,
                location=locate(source_map, f"{prefix}/candidate:measure"),
            )
        plan = level.practice
        if plan is None:
            continue
        if level.settings.progress_measure is None:
            errors.add(
                f"Level '{level.name}': practice at {locate(source_map, f'{prefix}/practice')} moves on the level's progress measure, "
                "but level.progress_measure is null. Name a declared measure.",
                code=ErrorCode.PRACTICE,
                location=locate(source_map, f"{prefix}/level:progress_measure"),
            )
        for index, stage in enumerate(plan.stages):
            for name, value in stage.settings.items():
                variable = variables.get(name)
                problem = practice_setting_problem(variable, name)
                if problem is None:
                    assert variable is not None
                    problem = setting_value_problem(variable, value)
                if problem is not None:
                    errors.add(
                        f"Level '{level.name}', practice stage '{stage.name}': {problem}.",
                        code=ErrorCode.PRACTICE,
                        location=locate(source_map, f"{prefix}/practice:stages[{index}].set.{name}"),
                    )
        prioritised = level.learner.replay.type in ("prioritized", "sequential_prioritized")
        scaled = level.learner.reward_transform.type == "running_scale"
        for field, formula, needed in (
            ("priority", plan.replay.priority, prioritised),
            ("keep_reward_scale", plan.replay.keep_reward_scale, scaled),
        ):
            _replay_decision(level, source_map, errors, field=field, formula=formula, needed=needed)
