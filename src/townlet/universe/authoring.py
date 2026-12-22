"""Public compiler queries for editors and other pack authoring tools."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from townlet.config.effects_config import EffectScope
from townlet.universe import families
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.compilers.expressions import expression_origin, level_namespace
from townlet.universe.compilers.vfs import VFSCompiler
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError, CompilationMessage, compilation_advisories
from townlet.universe.loaders.preflight import validate_config_dir
from townlet.universe.parsed_pack import ParsedPack
from townlet.universe.source_map import variable_location_key
from townlet.universe.stages import CompilationStage
from townlet.universe.validation.references import item_profile_error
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
    RECORD_CONTEXTS,
    REPLAY_ELIGIBILITY,
    REPLAY_PRIORITY,
    REWARD_POTENTIAL,
    REWARD_SCALE_RULE,
    REWARD_TERM,
    SPAWN_PREDICATE,
    TERMINAL_PREDICATE,
    TRANSITION_RULE,
    TRANSITION_WRITE,
    ItemBinding,
    Namespace,
    ReadContext,
    SpellingError,
    expression_sources,
    inline_expression_reads,
    profile_read_context,
)
from townlet.vfs.profiles import CircularDependencyError, VariableExpressionError
from townlet.world.expression.ast_nodes import Variable
from townlet.world.expression.checked import ExpressionCheckError, check_expr

__all__ = ["EXPRESSION_CONTEXTS", "CompileResult", "Diagnostic", "compile_result", "expression_symbols", "family_schema"]


def family_schema(family: str) -> dict[str, Any]:
    """Return a fresh, JSON-ready description of one authored declaration.

    The payload schema starts directly underneath the YAML wrapper. All references
    resolve within that schema, including for DTOs that model their own wrapper.
    """
    selected = next((entry for entry in families.FAMILIES if entry.key == family), None)
    if selected is None:
        raise ValueError(f"Unknown declaration family {family!r}")
    payload = selected.schema.model_json_schema(mode="validation", by_alias=True)
    if selected.dto_wrapper:
        inner = payload["properties"][selected.key]
        if "$defs" in payload:
            inner["$defs"] = payload["$defs"]
        payload = inner
    merge = selected.merge
    catalog = None
    if merge is not None:
        ordered = sorted(selected.ordered_lists)
        catalog = {
            "headers": sorted(merge.headers),
            "lists": sorted(merge.identity),
            "mappings": sorted(merge.keyed),
            "ordered": ordered,
        }
        if ordered:
            payload["properties"]["fragment_order"] = {
                "type": "object",
                "properties": {field: {"type": "integer"} for field in ordered},
                "additionalProperties": False,
                "minProperties": 1,
                "description": (
                    "For each nonempty list split across fragments in this scope, supply a distinct integer per contributor. "
                    "Lower positions come first. Omit entries for lists with a single contributor."
                ),
            }
    return {
        "wrapper": selected.key,
        "scope": selected.scope.name.lower(),
        "required": selected.required,
        "catalog": catalog,
        "payload": payload,
    }


_CONTEXTS = {
    "global_expression": GLOBAL_EXPRESSION,
    "agent_expression": AGENT_EXPRESSION,
    "rule": TRANSITION_RULE,
    "action_write": TRANSITION_WRITE,
    "action_predicate": ACTION_PREDICATE,
    "action_command": INTERACTION_PIPELINE,
    "affordance_predicate": AFFORDANCE_PIPELINE,
    "affordance_command": AFFORDANCE_PIPELINE,
    "spawn_predicate": SPAWN_PREDICATE,
    "terminal": TERMINAL_PREDICATE,
    "reward_term": REWARD_TERM,
    "reward_potential": REWARD_POTENTIAL,
    "practice_transition": PRACTICE_TRANSITION,
    "replay_eligible": REPLAY_ELIGIBILITY,
    "replay_priority": REPLAY_PRIORITY,
    "replay_keep_reward_scale": REWARD_SCALE_RULE,
    "candidate_replace": CANDIDATE_RULE,
}
EXPRESSION_CONTEXTS = (*_CONTEXTS, "item_hook", "effect_hook", "effect_duration")


def _read_context(raw: ParsedPack, context: str, owner: str | None) -> ReadContext:
    if context == "item_hook":
        if raw.items is not None:
            for position, item in enumerate(raw.items.item_types):
                if item.id == owner:
                    if problem := item_profile_error(raw, position, raw.source_map):
                        raise CompilationError(CompilationStage.RESOLVE.label, [problem])
                    return INTERACTION_PIPELINE.with_item(ItemBinding.of_profile(item.item_profile))
        raise ValueError(f"An item hook needs the ID of a declared item type, got {owner!r}")
    if context in {"effect_hook", "effect_duration"}:
        if raw.effects is not None:
            for effect in raw.effects.effect_definitions:
                if effect.id == owner:
                    binding = None
                    if effect.scope == EffectScope.ITEM:
                        binding = ANY_ITEM
                    if context == "effect_duration":
                        return EFFECT_DURATION.with_item(binding)
                    return EFFECT_PIPELINE.with_item(binding)
        raise ValueError(f"Context {context!r} needs a declared effect ID, got {owner!r}")
    if context not in _CONTEXTS:
        raise ValueError(f"Unknown expression context {context!r}. Choose one of {', '.join(EXPRESSION_CONTEXTS)}.")
    if owner is not None:
        raise ValueError(f"Expression context {context!r} takes no owner")
    return _CONTEXTS[context]


_INLINE_CONTEXTS = {
    "rule",
    "action_write",
    "action_command",
    "affordance_command",
    "spawn_predicate",
    "item_hook",
    "effect_hook",
    "effect_duration",
}


def _filter_inline_reads(raw: ParsedPack, namespace: Namespace, reads: ReadContext, symbols: dict[str, str]) -> None:
    """Use the profile compiler's expansion rules before suggesting a read at an early consumer."""
    checked = {}
    for index, declaration in enumerate(raw.variables.declarations):
        if declaration.expression is None:
            continue
        key = raw.variables.expression_site(index)
        origin = expression_origin(raw.source_map, raw.experiment_dir, key)
        try:
            checked[key] = check_expr(declaration.expression, origin, profile_read_context(declaration.scope), namespace)
        except ExpressionCheckError as error:
            raise CompilationError(
                CompilationStage.RESOLVE.label,
                [CompilationMessage(code or ErrorCode.VFS_PROFILE_COMPILE, message, origin.location) for code, message in error.problems],
            ) from error
    if not checked:
        return
    try:
        profiles = VFSCompiler().compile_profiles(raw.variables, checked)
    except (CircularDependencyError, VariableExpressionError) as error:
        location = raw.source_map.lookup(variable_location_key(None, error.variable_id))
        raise CompilationError(
            CompilationStage.SHARED.label, [CompilationMessage(ErrorCode.VFS_PROFILE_COMPILE, str(error), location)]
        ) from error
    sources = expression_sources((profiles.global_profile, profiles.agent_profile))
    for name in sources.keys() & symbols.keys():
        try:
            inline_expression_reads(Variable(name), sources, consumer=reads.label, enclosing_depth=0)
        except SpellingError:
            del symbols[name]


def expression_symbols(experiment_dir: Path, *, level: str, context: str, owner: str | None) -> dict[str, str]:
    """Map direct read spellings to expression types at the entry of an expression site.

    Use the item type ID for an item hook or the effect ID for an effect hook or duration.
    The expression being edited need not compile. Early consumers require valid variable profiles.
    Nested locals and reduction arguments have their own lexical contexts.
    """
    directory = Path(experiment_dir).resolve()
    validate_config_dir(directory)
    raw = ParsedPack.from_experiment_dir(directory)
    if level not in raw.levels:
        raise ValueError(f"Unknown level {level!r} in {directory}")
    reads = _read_context(raw, context, owner)
    if reads in RECORD_CONTEXTS:
        return dict(reads.locals)  # A training record has no clock and no variables.
    namespace = level_namespace(raw, level)
    symbols = namespace.schema(reads)
    if context in _INLINE_CONTEXTS:
        _filter_inline_reads(raw, namespace, reads, symbols)
    return symbols


@dataclass(frozen=True, kw_only=True)
class Diagnostic(CompilationMessage):
    """A structured compiler diagnostic with its reporting stage."""

    stage: str


@dataclass(frozen=True)
class CompileResult:
    """The compiled universe on success, plus diagnostics in reporting order."""

    universe: CompiledUniverse | None
    diagnostics: tuple[Diagnostic, ...]


def compile_result(experiment_dir: Path, *, cache: Literal["off", "read", "read_write"]) -> CompileResult:
    """Compile a pack, returning authoring errors as data. Programmer errors propagate."""
    if cache not in ("off", "read", "read_write"):
        raise ValueError(f"Unknown cache mode {cache!r}. Choose off, read or read_write.")
    compiler = UniverseCompiler()
    try:
        universe = compiler.compile(Path(experiment_dir), use_cache=cache != "off", write_cache=cache == "read_write")
    except CompilationError as error:
        stage, messages = error.stage, error.diagnostics
        compiled = None
    else:
        stage, messages = CompilationStage.LEVELS.label, compilation_advisories(universe, compiler.source_map)
        compiled = universe
    diagnostics = tuple(
        Diagnostic(
            stage=stage,
            code=message.code,
            message=message.message,
            location=message.location,
            suggested_edit=message.suggested_edit,
            field_path=message.field_path,
            column=message.column,
        )
        for message in messages
    )
    return CompileResult(compiled, diagnostics)
