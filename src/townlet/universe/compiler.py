"""UniverseCompiler implementation (see stages.CompilationStage for the pipeline order)."""

from __future__ import annotations

import hashlib
import logging
import os
import sys
from pathlib import Path

import torch
import yaml

from townlet.config.arena_config import ArenaConfig, GridArena
from townlet.config.rules_config import effective_rule_sources
from townlet.effects.catalog import EffectCatalog
from townlet.effects.schema import CommandNode
from townlet.identity import identity
from townlet.substrate.base import SpatialSubstrate
from townlet.substrate.factory import SubstrateFactory
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.declarations import DeclarationStore
from townlet.universe.dto import UniverseMetadata
from townlet.universe.dto.token_spec import degraded_lines, identity_keys
from townlet.universe.error_codes import ErrorCode
from townlet.universe.families import (
    FamilyHashes,
    HashContext,
    effective_values,
    level_hashes,
    pack_hashes,
)
from townlet.universe.raw_configs_v21 import CurriculumLevel, RawConfigsV21
from townlet.universe.token_hashes import (
    compute_observation_schema_hash,
    compute_token_layout_hash,
    compute_token_type_schema_hash,
)
from townlet.vfs.history import collect_history_requirements
from townlet.vfs.namespace import expression_sources
from townlet.vfs.profiles import CircularDependencyError, VariableExpressionError
from townlet.vfs.schema import VariableScope
from townlet.vfs.schema_hashes import (
    compute_action_schema_hash,
    compute_expression_schema_hash,
    compute_variable_schema_hash,
    compute_vfs_hash,
)
from townlet.vfs.transition_schedule import WriteOrderRefusal, lower_transition_schedule, write_order_refusals
from townlet.vfs.vtc import VTCWriteRefusalError
from townlet.world.expression.checked import Expr
from townlet.world.expression.type_checker import TypeCheckError

from .compiled import CompiledVFSProfiles
from .compilers.actions import ActionCompiler
from .compilers.effects import EffectCompileError, EffectsCompiler, level_command_prefixes
from .compilers.expressions import CheckedExpressions, resolve_expressions
from .compilers.legality import lower_legality
from .compilers.metadata import SCHEMA_VERSION, MetadataCompiler
from .compilers.observation import ObservationCompiler, declared_traits
from .compilers.rewards import lower_rewards
from .compilers.terminals import lower_terminals
from .compilers.vfs import VFSCompiler, compile_item_spawn_conditions
from .errors import CompilationError, CompilationErrorCollector, CompilationMessage
from .loaders.preflight import validate_config_dir
from .pipeline import CompiledLevelBundle, SharedCompilerArtifacts
from .source_map import SourceMap, locate, variable_location_key
from .stages import CompilationStage
from .validation.limits import (
    MAX_CACHE_FILE_SIZE,
    validate_v21_limits,
)
from .validation.references import build_symbol_table, resolve_references
from .validation.semantics import select_primary_level, validate_arena_reachability, validate_v21_semantics

logger = logging.getLogger(__name__)

COMPILER_VERSION = "0.1.0"


def _write_ref_location(ref: tuple[str, str | int, int], raw: RawConfigsV21, level_name: str) -> str:
    """``file:line`` of one write a write-order refusal names."""
    kind, owner, write_index = ref
    if kind == "action":
        custom = [action.name for action in raw.actions.actions.custom_actions]
        if owner in custom:
            return locate(raw.source_map, f"actions:custom_actions[{custom.index(str(owner))}].writes[{write_index}]")
        # An engine action (an affordance's or the substrate's): its writes are not authored
        # in actions.yaml, so the action's own name is the location.
        return f"action `{owner}`"
    level_key = f"levels/{level_name}/rules:rules[{owner}].writes[{write_index}]"
    if raw.source_map is not None and raw.source_map.exact(level_key) is not None:
        return locate(raw.source_map, level_key)
    return locate(raw.source_map, f"rules:rules[{owner}].writes[{write_index}]")


def _write_order_message(refusal: WriteOrderRefusal, raw: RawConfigsV21, level_name: str) -> str:
    """The located message for one write-order refusal."""
    first_at = _write_ref_location(refusal.first_ref, raw, level_name)
    second_at = _write_ref_location(refusal.second_ref, raw, level_name)
    first_name = refusal.first.split("`")[1]
    second_name = refusal.second.split("`")[1]
    if refusal.composition == "clamp":
        return (
            f"{refusal.first} ({first_at}) clamps an `additive_delta` on `{refusal.target}` in `{refusal.phase}`, which "
            f"{refusal.second} ({second_at}) also writes. The deltas on one target are summed and the declared bounds "
            "clamp once when the phase commits, so a clamp between them would make the result depend on their order. "
            f"Remove the `clamp:`, or declare bounds on `{refusal.target}`."
        )
    if refusal.first.startswith("rule ") and refusal.second.startswith("rule "):
        pair = f"rules `{first_name}` ({first_at}) and `{second_name}` ({second_at})"
    else:
        pair = f"{refusal.first} ({first_at}) and {refusal.second} ({second_at})"
    if refusal.composition == "overwrite":
        consequence = f"if both fire, `{second_name}` replaces `{first_name}` and `{first_name}`'s change is lost"
    else:
        consequence = f"if both fire, the result depends on which of `{first_name}` and `{second_name}` composes first"
    return (
        f"{pair} both store `{refusal.target}` in `{refusal.phase}`. They read one snapshot, so {consequence}. "
        "Use `additive_delta` with value `-c`, or give each a `priority`."
    )


class UniverseCompiler:
    """Entry point for compiling config packs into CompiledUniverse artifacts."""

    def __init__(self) -> None:
        self._observation_compiler = ObservationCompiler()
        self._action_compiler = ActionCompiler()
        self._effects_compiler = EffectsCompiler()
        self._metadata_compiler = MetadataCompiler(
            schema_version=SCHEMA_VERSION,
            compiler_version=COMPILER_VERSION,
            get_git_sha=self._get_git_sha,
        )
        self._vfs_compiler = VFSCompiler()

    def _log_stage(self, stage: CompilationStage) -> None:
        """Emit a concise stage marker for pipeline tracing."""
        logger.info("%s", stage.label)

    def compile(
        self, experiment_dir: Path, primary_level: str | None = None, use_cache: bool = True, *, write_cache: bool = True
    ) -> CompiledUniverse:
        """Compile a multi-level universe, optionally reading but never writing when write_cache is false."""
        if primary_level is None:
            raise ValueError("UniverseCompiler.compile requires an explicit primary_level; implicit level selection is not allowed.")
        experiment_dir = Path(experiment_dir).resolve()
        self.config_pack_path = experiment_dir

        validate_config_dir(experiment_dir)

        # Stage 0 preflight: scoping (no YAML parsing yet)
        declarations = DeclarationStore.discover(experiment_dir)

        # The cache path is derived from primary_level, so an unknown level must be
        # rejected BEFORE it can name an artifact. Exact-name membership against the
        # directory listing — not is_dir(), which admits "." and "..".
        self._validate_primary_level_exists(experiment_dir, primary_level)

        # Optional cache fast-path
        cache_path = self._cache_artifact_path(experiment_dir, primary_level)
        config_hash, provenance_id = self._build_cache_fingerprint(declarations)

        if use_cache and cache_path.exists():
            cached = self._read_cache_artifact(cache_path)
            if cached is not None:
                # OUTSIDE the defensive read above, deliberately. A raise left inside
                # that broad `except Exception` is downgraded to a warning and compile()
                # returns normally — verified by execution — so a mislabelled artifact
                # would silently recompile instead of failing loudly.
                if cached.metadata.primary_level != primary_level:
                    raise CompilationError(
                        CompilationStage.PREFLIGHT.label,
                        [
                            CompilationMessage(
                                code=ErrorCode.ARTIFACT_LOAD_REFUSED,
                                message=(
                                    f"Compiled artifact declares primary_level '{cached.metadata.primary_level}' "
                                    f"but was loaded for '{primary_level}'. The cache is mislabelled; "
                                    "delete .compiled/ and recompile."
                                ),
                                location=f"{cache_path}:1",
                            )
                        ],
                    )

                staleness = self._snapshot_staleness(cached, declarations, config_hash, provenance_id)
                if not staleness:
                    logger.info("Loading compiled universe from cache: %s", cache_path)
                    return cached
                logger.info("Cache stale for %s (%s); recompiling.", cache_path, "; ".join(staleness))

        # Stage 0 preflight: YAML syntax validation (lightweight)

        self._log_stage(CompilationStage.PARSE)
        raw = RawConfigsV21.from_declarations(declarations)
        # Discovery retains source marks outside authored mapping keys;
        # the typed declaration products never receive metadata fields.
        source_map = declarations.source_map

        self._log_stage(CompilationStage.LIMITS)
        validate_v21_limits(raw, experiment_dir, source_map)

        self._log_stage(CompilationStage.SEMANTICS)
        substrates = self._build_substrates(raw)
        validate_v21_semantics(raw, experiment_dir, source_map)
        arena_errors = CompilationErrorCollector(stage=CompilationStage.SEMANTICS.label)
        custom_names = {custom.name for custom in raw.actions.actions.custom_actions}
        for name, level in raw.levels.items():
            location = locate(source_map, f"levels/{name}/arena", f"{experiment_dir}/levels/{name}/arena.yaml:1")
            validate_arena_reachability(level, substrates[name], custom_names, location, arena_errors)
        arena_errors.check_and_raise()

        self._log_stage(CompilationStage.SYMBOLS)
        symbol_table = build_symbol_table(raw, source_map)

        self._log_stage(CompilationStage.RESOLVE)
        resolve_references(raw, symbol_table, experiment_dir, source_map)
        primary_level = select_primary_level(raw.levels, primary_level)
        checked = resolve_expressions(raw, source_map, primary_level)
        self._resolve_presentation(raw, source_map)

        from townlet.universe.validation.spawn_cycles import validate_spawn_cycles
        from townlet.universe.validation.static_access import validate_static_write_targets

        validate_static_write_targets(raw, source_map, checked.target_types())
        validate_spawn_cycles(raw.effects, source_map)

        temporal_supported = raw.stratum.stratum.temporal_support == "enabled"

        self._log_stage(CompilationStage.SHARED)
        try:
            shared_artifacts = self._stage_6_prepare_shared_artifacts(
                raw,
                experiment_dir,
                primary_level=primary_level,
                temporal_supported=temporal_supported,
                checked=checked,
            )
        except (CircularDependencyError, VariableExpressionError) as exc:
            # A variable's refusal is located at its declaration (VFS round-2 S5 follow-up).
            raise self._vfs_domain_compilation_error(
                CompilationStage.SHARED.label,
                ErrorCode.VFS_PROFILE_COMPILE,
                locate(source_map, variable_location_key(None, exc.variable_id), source_map.lookup("variables") or f"{experiment_dir}:1"),
                exc,
            ) from exc
        except TypeCheckError as exc:
            raise self._vfs_domain_compilation_error(
                CompilationStage.SHARED.label,
                ErrorCode.VFS_PROFILE_COMPILE,
                source_map.lookup("variables") or f"{experiment_dir}:1",
                exc,
            ) from exc

        self._log_stage(CompilationStage.LEVELS)
        try:
            level_bundle = self._stage_7_compile_levels(
                raw,
                experiment_dir,
                substrates=substrates,
                primary_level=primary_level,
                compiled_vfs_profiles=shared_artifacts.compiled_vfs_profiles,
                effect_metadata=shared_artifacts.effect_metadata,
                config_hash=config_hash,
                config_mtime=declarations.config_mtime,
                provenance_id=provenance_id,
                temporal_supported=temporal_supported,
                checked=checked,
            )
        except (CircularDependencyError, TypeCheckError) as exc:
            raise self._vfs_domain_compilation_error(
                CompilationStage.LEVELS.label,
                ErrorCode.VFS_LEVEL_COMPILE,
                experiment_dir / "levels",
                exc,
            ) from exc

        shared_profiles = shared_artifacts.compiled_vfs_profiles
        effect_expressions = {key: expr for key, expr in checked.sites.items() if key.startswith("effects:")}
        effect_commands = {key: nodes for key, nodes in checked.commands.items() if key.startswith("effects:")}
        try:
            compiled_effect_catalog = self._effects_compiler.lower_catalog(
                shared_artifacts.effect_metadata,
                self._effects_compiler.build_symbols(
                    variables=level_bundle.primary_meta.vfs_variables,
                    compiled_vfs_profiles=shared_profiles,
                    expressions=expression_sources((shared_profiles.global_profile, shared_profiles.agent_profile)),
                    time_enabled=temporal_supported,
                ),
                effect_expressions,
                effect_commands,
            )
        except EffectCompileError as exc:
            raise CompilationError(
                CompilationStage.SHARED.label,
                [
                    CompilationMessage(
                        code=ErrorCode.EFFECT_COMPILE,
                        message=str(exc),
                        location=locate(source_map, exc.origin, locate(source_map, f"effects:{exc.effect_id}")),
                    )
                ],
            ) from exc.__cause__
        self._log_stage(CompilationStage.EMIT)
        if use_cache:
            current = DeclarationStore.discover(experiment_dir)
            if current.document_text != declarations.document_text or current.config_mtime != declarations.config_mtime:
                raise CompilationError(
                    CompilationStage.EMIT.label,
                    [
                        CompilationMessage(
                            code=ErrorCode.CONFIG_CHANGED,
                            message="Config pack changed during compilation; retry.",
                            location=str(experiment_dir),
                        )
                    ],
                )
        compiled = self._stage_8_emit_artifact(
            raw,
            experiment_dir,
            cache_path,
            use_cache and write_cache,
            level_bundle.universe_metadata,
            level_bundle.all_levels,
            shared_artifacts.compiled_vfs_profiles,
            compiled_effect_catalog,
            effect_expressions,
            effect_commands,
            level_bundle.vfs_evaluation_marks,
            shared_artifacts.vfs_history_spec,
            pack_hashes(
                raw.family_values,
                level_bundle.all_levels[primary_level].family_hashes,
                HashContext(
                    checked.sites,
                    checked.levels[primary_level],
                    primary_level,
                    None,
                ),
            ),
        )
        return compiled

    def _resolve_presentation(self, raw: RawConfigsV21, source_map: SourceMap) -> None:
        """Stage 5 – a presentation entry must name a variable it can draw, or an affordance the pack declares.

        ``presentation.meters`` lists variables to draw as bars: each names a bounded agent-scope
        scalar of the pack's ``variables`` (a bar needs a range).

        Presentation is observer-only: it rides on the artifact so the observer reads
        one vocabulary, but it enters no semantic hash. Resolving its references here is what
        makes a declaration for something the universe lacks a located compile refusal rather
        than a key the frontend silently ignores.
        """
        presentation = raw.presentation
        if presentation is None:
            return
        env = raw.environment.environment
        drawable = {
            variable.id: variable.bounds
            for variable in raw.variables.declarations
            if variable.scope == VariableScope.AGENT and variable.type == "scalar" and variable.bounds is not None
        }
        affordance_names = {affordance.name for affordance in env.affordances}
        errors = CompilationErrorCollector(stage=CompilationStage.RESOLVE.label)
        for name, entry in presentation.meters.items():
            if name not in drawable:
                errors.add(
                    f"Presentation draws '{name}' as a bar, but the pack's variables declare no bounded agent-scope scalar "
                    f"'{name}' (drawable: {sorted(drawable)}).",
                    code=ErrorCode.UAC_RES_PRESENTATION,
                    location=locate(source_map, f"presentation:meters.{name}"),
                )
                continue
            low, high = drawable[name]
            thresholds = {"critical_below": entry.critical_below, "critical_above": entry.critical_above}
            for field, threshold in thresholds.items():
                if threshold is not None and not low <= threshold <= high:
                    errors.add(
                        f"Presentation marks '{name}' critical {field.removeprefix('critical_')} {threshold!r}, outside its "
                        f"declared bounds [{low!r}, {high!r}]: the value could never cross it.",
                        code=ErrorCode.UAC_RES_PRESENTATION,
                        location=locate(source_map, f"presentation:meters.{name}"),
                    )
            if entry.critical_below is not None and entry.critical_above is not None and entry.critical_below >= entry.critical_above:
                errors.add(
                    f"Presentation marks '{name}' critical below {entry.critical_below!r} and above {entry.critical_above!r}: "
                    "every value would be critical. critical_below must be less than critical_above.",
                    code=ErrorCode.UAC_RES_PRESENTATION,
                    location=locate(source_map, f"presentation:meters.{name}"),
                )
        for name in presentation.affordances:
            if name not in affordance_names:
                errors.add(
                    f"Presentation declares affordance '{name}', which the pack does not declare "
                    f"(declared affordances: {sorted(affordance_names)}).",
                    code=ErrorCode.UAC_RES_PRESENTATION,
                    location=locate(source_map, f"presentation:affordances.{name}"),
                )
        errors.check_and_raise()

    def _vfs_domain_compilation_error(
        self,
        stage: str,
        code: ErrorCode,
        location: Path | str,
        exc: Exception,
    ) -> CompilationError:
        """Convert VFS/domain exceptions into compiler diagnostics."""
        return CompilationError(
            stage,
            [
                CompilationMessage(
                    code=code,
                    message=str(exc),
                    location=str(location),
                )
            ],
        )

    def _stage_6_prepare_shared_artifacts(
        self,
        raw: RawConfigsV21,
        experiment_dir: Path,
        *,
        primary_level: str,
        temporal_supported: bool,
        checked: CheckedExpressions,
    ) -> SharedCompilerArtifacts:
        """Stage 6 – build shared schemas (VFS) and compile effects catalog."""
        compiled_vfs_profiles = self._vfs_compiler.compile_profiles(raw.variables, checked.sites)

        # Every history ring either profile reads, at its deepest lag (WP14). The profile
        # compile above has already refused any temporal call the runtime cannot serve.
        vfs_history_spec = collect_history_requirements(compiled_vfs_profiles.global_profile, compiled_vfs_profiles.agent_profile)

        return SharedCompilerArtifacts(
            compiled_vfs_profiles=compiled_vfs_profiles,
            effect_metadata=self._effects_compiler.effect_metadata(raw.effects),
            vfs_history_spec=vfs_history_spec,
        )

    @staticmethod
    def _build_substrates(raw: RawConfigsV21) -> dict[str, SpatialSubstrate]:
        substrates = {}
        for name, level in raw.levels.items():
            try:
                substrates[name] = SubstrateFactory.build(raw.stratum.stratum.substrate, level.arena)
            except ValueError as exc:
                key = f"levels/{name}/arena"
                fallback = f"{raw.experiment_dir / 'levels' / name / 'arena.yaml'}:1"
                raise CompilationError(
                    CompilationStage.SEMANTICS.label,
                    [CompilationMessage(ErrorCode.ARENA_INVALID, str(exc), locate(raw.source_map, key, fallback))],
                ) from exc
        return substrates

    def _stage_7_compile_levels(
        self,
        raw: RawConfigsV21,
        experiment_dir: Path,
        *,
        substrates: dict[str, SpatialSubstrate],
        primary_level: str,
        compiled_vfs_profiles: CompiledVFSProfiles | None,
        effect_metadata: EffectCatalog | None,
        config_hash: str,
        config_mtime: float,
        provenance_id: str,
        temporal_supported: bool,
        checked: CheckedExpressions,
    ) -> CompiledLevelBundle:
        """Stage 7 – compile level metadata and derived schemas."""
        all_levels: dict[str, CompiledUniverse.LevelMetadata] = {}
        for level_name, level in raw.levels.items():
            logger.info("Compiling level: %s", level_name)
            try:
                all_levels[level_name] = self._compile_level(
                    raw,
                    level_name,
                    level,
                    substrate=substrates[level_name],
                    compiled_vfs_profiles=compiled_vfs_profiles,
                    effect_metadata=effect_metadata,
                    checked=checked,
                )
            except ValueError as exc:
                # Nothing leaves the level stage unlocated: a refusal raised below the
                # compiler (a substrate constructor, a schedule builder) that carries no
                # code of its own is reported against the level it was compiling.
                raise CompilationError(
                    CompilationStage.LEVELS.label,
                    [
                        CompilationMessage(
                            code=ErrorCode.LEVEL_COMPILE_REFUSED,
                            message=f"{type(exc).__name__}: {exc}",
                            location=f"{experiment_dir / 'levels' / level_name}:1",
                        )
                    ],
                ) from exc

        primary_meta = all_levels[primary_level]

        universe_metadata = self._metadata_compiler.build_universe_metadata(
            raw,
            primary_meta,
            experiment_dir=experiment_dir,
            config_hash=config_hash,
            config_mtime=config_mtime,
            provenance_id=provenance_id,
        )

        vfs_evaluation_marks = self._vfs_compiler.derive_evaluation_marks(raw.variables)

        return CompiledLevelBundle(
            all_levels=all_levels,
            primary_meta=primary_meta,
            universe_metadata=universe_metadata,
            vfs_evaluation_marks=vfs_evaluation_marks,
        )

    def _compile_level(
        self,
        raw: RawConfigsV21,
        level_name: str,
        level: CurriculumLevel,
        *,
        substrate: SpatialSubstrate,
        compiled_vfs_profiles: CompiledVFSProfiles | None,
        effect_metadata: EffectCatalog | None,
        checked: CheckedExpressions,
    ) -> CompiledUniverse.LevelMetadata:
        """Compile one level's metadata, token spec, schedule and hashes."""
        action_metadata = self._action_compiler.build_action_space_metadata(
            substrate,
            raw.actions,
            level.curriculum.curriculum.enabled_actions,
            level.affordances,
            raw.items,
            raw.action_label_overrides,
            level_name=level_name,
            source_map=raw.source_map,
        )
        runtime_action_space = self._action_compiler.build_runtime_action_space(action_metadata)
        legality = lower_legality(level, runtime_action_space, checked.levels[level_name], source_map=raw.source_map, substrate=substrate)
        action_schema_hash = compute_action_schema_hash(runtime_action_space.actions, checked.levels[level_name])
        affordance_metadata = self._metadata_compiler.build_affordance_metadata(level.affordances)

        level_values, replacements = effective_values(raw.family_values, level.family_values)
        if level.arena is not None and isinstance(level.arena.arena, GridArena):
            level_values["arena"] = ArenaConfig(arena=level.arena.arena.lower_zones())
        brain = raw.brain_for_level(level)
        vfs_variables = self._vfs_compiler.build_runtime_variables(
            raw.variables,
            affordances=[affordance.name for affordance in level.affordances.affordances],
            deployed=level.curriculum.curriculum.enabled_affordances,
        )

        # The token observation artifact IS the compiler's observation product
        # (unit-3 Task-10 cut). It is built BEFORE `observation_schema_hash`, which
        # is now computed over it (token-obs spec §5) and enters slot 2 of the
        # VFS identity alongside the action, state and dynamics products.
        # Token-spec refusals (exposure, capacity, identity) leave the observation
        # compiler as located LEVELS-stage CompilationErrors with their error code.
        token_spec, token_advisories, binding_degradations = self._observation_compiler.build_token_spec(
            substrate,
            level.affordances,
            raw.items,
            effect_metadata,
            compiled_vfs_profiles,
            vfs_variables,
            # The level's effective brain determines whether the token identity check applies.
            brain,
            traits=declared_traits(raw.variables, raw.effects, level.affordances),
            enabled_affordances=level.curriculum.curriculum.enabled_affordances,
            partial_vision=level.curriculum.curriculum.active_vision == "partial",
            level_name=level_name,
            source_map=raw.source_map,
        )
        token_type_schema_hash = compute_token_type_schema_hash(token_spec)
        layout_hash = compute_token_layout_hash(token_spec)
        for advisory in token_advisories:
            logger.warning("[%s] %s", level_name, advisory)
        for line in degraded_lines(binding_degradations):
            logger.warning("[%s] %s", level_name, line)

        observation_schema_hash = compute_observation_schema_hash(token_spec)
        assert compiled_vfs_profiles is not None and compiled_vfs_profiles.item_profiles is not None
        variable_schema_hash = compute_variable_schema_hash(vfs_variables, compiled_vfs_profiles.item_profiles)
        try:
            transition_schedule = lower_transition_schedule(
                runtime_action_space=runtime_action_space,
                level=level,
                level_name=level_name,
                vfs_variables=vfs_variables,
                expression_profiles=(compiled_vfs_profiles.global_profile, compiled_vfs_profiles.agent_profile),
                checked=checked.levels[level_name],
            )
        except VTCWriteRefusalError as exc:
            codes = {
                "type": ErrorCode.VTC_WRITE_TYPE,
                "depth": ErrorCode.EXPRESSION_DEPTH,
                "phase": ErrorCode.UAC_STATIC_WRITE,
                "scope": ErrorCode.UAC_STATIC_WRITE,
            }
            raise CompilationError(
                CompilationStage.LEVELS.label,
                [
                    CompilationMessage(
                        code=codes[refusal.kind],
                        message=refusal.message,
                        location=refusal.origin.location if refusal.origin is not None else locate(raw.source_map, refusal.origin_key),
                    )
                    for refusal in exc.refusals
                ],
            ) from exc
        order_refusals = write_order_refusals(transition_schedule, rule_sources=effective_rule_sources(level.rules))
        if order_refusals:
            raise CompilationError(
                CompilationStage.LEVELS.label,
                [
                    CompilationMessage(
                        code=ErrorCode.VTC_WRITE_ORDER,
                        message=_write_order_message(refusal, raw, level_name),
                        location=_write_ref_location(refusal.second_ref, raw, level_name),
                    )
                    for refusal in order_refusals
                ],
            )
        transition_graph_hash = identity(transition_schedule)
        expression_schema_hash = compute_expression_schema_hash(
            global_profile=compiled_vfs_profiles.global_profile,
            agent_profile=compiled_vfs_profiles.agent_profile,
        )
        vfs_hash = compute_vfs_hash(
            variable_schema_hash, observation_schema_hash, action_schema_hash, transition_graph_hash, expression_schema_hash
        )

        hashes = level_hashes(
            level_values,
            HashContext(checked.sites, checked.levels[level_name], level_name, transition_schedule.transition_rule_program),
        )
        level_expressions = dict(checked.levels[level_name])
        level_commands = {key: nodes for key, nodes in checked.commands.items() if key.startswith(level_command_prefixes(level_name))}
        sources = expression_sources((compiled_vfs_profiles.global_profile, compiled_vfs_profiles.agent_profile))
        interactions = self._effects_compiler.lower_interactions(
            level_name,
            level.affordances.affordances,
            raw.items,
            raw.actions.actions.custom_actions,
            self._effects_compiler.build_symbols(
                variables=vfs_variables,
                compiled_vfs_profiles=compiled_vfs_profiles,
                expressions=sources,
                time_enabled=raw.stratum.stratum.temporal_support == "enabled",
            ),
            source_map=raw.source_map,
            checked=level_expressions,
            commands=level_commands,
        )
        terminal_program = lower_terminals(level, level_expressions)
        spawn_program = (
            None
            if level.items_appearance is None
            else compile_item_spawn_conditions(
                level.items_appearance,
                checked=level_expressions,
                expressions=sources,
                source_map=raw.source_map,
                level_name=level_name,
            )
        )
        return CompiledUniverse.LevelMetadata(
            family_values=level_values,
            curriculum=level.curriculum,
            substrate=substrate,
            level_expressions=level_expressions,
            level_commands=level_commands,
            interactions=interactions,
            spawn_program=spawn_program,
            terminal_program=terminal_program,
            legality_program=legality,
            reward_program=lower_rewards(raw, level_name, terminal_program, source_map=raw.source_map),
            family_hashes=hashes,
            replacements=replacements,
            level_name=level_name,
            action_metadata=action_metadata,
            runtime_action_space=runtime_action_space,
            action_schema_hash=action_schema_hash,
            transition_graph_hash=transition_graph_hash,
            vfs_hash=vfs_hash,
            affordance_metadata=affordance_metadata,
            observation_schema_hash=observation_schema_hash,
            vfs_variables=vfs_variables,
            variable_schema_hash=variable_schema_hash,
            transition_schedule=transition_schedule,
            token_spec=token_spec,
            token_type_schema_hash=token_type_schema_hash,
            layout_hash=layout_hash,
            token_advisories=token_advisories,
            binding_degradations=binding_degradations,
            identity_keys=identity_keys(token_spec),
        )

    def _stage_8_emit_artifact(
        self,
        raw: RawConfigsV21,
        experiment_dir: Path,
        cache_path: Path,
        write_cache: bool,
        universe_metadata: UniverseMetadata,
        all_levels: dict[str, CompiledUniverse.LevelMetadata],
        compiled_vfs_profiles: CompiledVFSProfiles | None,
        compiled_effect_catalog: EffectCatalog | None,
        effect_expressions: dict[str, Expr],
        effect_commands: dict[str, tuple[CommandNode, ...]],
        vfs_evaluation_marks: dict[str, set[str]] | None,
        vfs_history_spec: dict[str, int],
        hashes: FamilyHashes,
    ) -> CompiledUniverse:
        """Stage 8 – emit the compiled artifact and persist cache."""
        compiled = CompiledUniverse(
            metadata=universe_metadata,
            family_values=raw.family_values,
            family_hashes=hashes,
            compiled_vfs_profiles=compiled_vfs_profiles,
            compiled_effect_catalog=compiled_effect_catalog,
            effect_expressions=effect_expressions,
            effect_commands=effect_commands,
            vfs_history_spec=vfs_history_spec or None,
            vfs_evaluation_marks=vfs_evaluation_marks,
            experiment_dir=experiment_dir,
            all_levels=all_levels,
        )
        if write_cache:
            # A failed cache write fails the compile. The user asked for an artifact;
            # reporting success while writing nothing is how hamlet-a141ab5db3 stayed
            # invisible (a downgraded logger.warning the CLI never displayed).
            try:
                cache_dir = self._cache_directory_for(experiment_dir)
                self._prepare_cache_directory(cache_dir)
                compiled.save_to_cache(cache_path)
            except Exception as exc:
                raise CompilationError(
                    stage="Cache Write",
                    errors=[
                        CompilationMessage(
                            code=ErrorCode.CACHE_WRITE_FAILED,
                            message=f"Failed to write cache artifact: {type(exc).__name__}: {exc}",
                            location=f"{cache_path}:1",
                        )
                    ],
                    hints=["Pass --no-cache to compile without persisting an artifact."],
                ) from exc
            logger.info("Saved compiled universe cache to %s", cache_path)

        return compiled

    def _build_cache_fingerprint(self, declarations: DeclarationStore) -> tuple[str, str]:
        """Return ``(config_hash, provenance_id)`` for the pack at ``config_dir``.

        ``config_hash`` is the pack's content (two identical packs share it). The
        provenance carries everything else an artifact depends on: the resolved pack
        path (an artifact copied with its pack belongs to the source, not the copy), the
        bytes of the townlet source tree (an uncommitted compiler edit moves it; a commit
        that touches no source does not), and the interpreter/dependency versions.
        """
        config_hash = self._compute_config_hash(declarations)
        config_dir = declarations.experiment_dir
        python_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        from pydantic import __version__ as pydantic_version  # lazy import to avoid startup penalty

        provenance = self._compute_provenance_id(
            config_hash=config_hash,
            experiment_dir=str(Path(config_dir).resolve()),
            compiler_version=COMPILER_VERSION,
            source_digest=self._compute_package_source_digest(),
            python_version=python_version,
            torch_version=torch.__version__,
            pydantic_version=pydantic_version,
        )
        return config_hash, provenance

    def cache_staleness(self, compiled: CompiledUniverse, config_dir: Path) -> list[str]:
        """Say why ``compiled`` no longer matches the pack at ``config_dir``; empty when fresh.

        The single freshness rule, shared by the compile cache fast-path and ``inspect``:
        the artifact must have been compiled from this pack path, with this pack content
        and executable provenance, and no pack file may be newer than the compile.
        """
        config_dir = Path(config_dir).resolve()
        if not config_dir.is_dir():
            return [f"source pack {config_dir} does not exist"]
        try:
            declarations = DeclarationStore.discover(config_dir)
        except CompilationError as exc:
            return [str(exc)]
        config_hash, provenance_id = self._build_cache_fingerprint(declarations)
        return self._snapshot_staleness(compiled, declarations, config_hash, provenance_id)

    def _snapshot_staleness(
        self, compiled: CompiledUniverse, declarations: DeclarationStore, config_hash: str, provenance_id: str
    ) -> list[str]:
        meta = compiled.metadata
        reasons: list[str] = []
        if compiled.experiment_dir is None or Path(compiled.experiment_dir).resolve() != declarations.experiment_dir:
            reasons.append(f"compiled from {compiled.experiment_dir}, not {declarations.experiment_dir}")
        if meta.config_hash != config_hash:
            reasons.append("pack content changed since compile (config_hash differs)")
        elif meta.provenance_id != provenance_id:
            # provenance_id folds in config_hash, so it is only informative when the content matches.
            reasons.append("compiler provenance changed (pack path, townlet source, or python/torch/pydantic version)")
        if meta.config_mtime < declarations.config_mtime:
            reasons.append("a pack file was modified after compile")
        return reasons

    def _cache_directory_for(self, config_dir: Path) -> Path:
        """Return the cache directory path for a config pack."""

        return config_dir / ".compiled"

    def _validate_primary_level_exists(self, config_dir: Path, primary_level: str) -> None:
        """Reject an unknown primary level before it can name a cache artifact.

        Mirrors ``select_primary_level``'s message, which runs much later (after
        YAML load). Without this, an unknown level names a cache path nothing will
        ever hit and the failure surfaces far from its cause.
        """

        levels_dir = config_dir / "levels"
        # Directories only: a stray file in levels/ (README.md) is not a level.
        # Exact-name membership, not (levels_dir / name).is_dir(), which would admit
        # "." and ".." and nested paths.
        available = (
            sorted(entry.name for entry in levels_dir.iterdir() if entry.is_dir() and not entry.name.startswith("."))
            if levels_dir.is_dir()
            else []
        )
        if primary_level not in available:
            raise CompilationError(
                CompilationStage.PREFLIGHT.label,
                [
                    CompilationMessage(
                        code=ErrorCode.PRIMARY_LEVEL_UNKNOWN,
                        message=f"Primary level '{primary_level}' not found. Available: {available}",
                        location=f"{levels_dir}:1",
                    )
                ],
            )

    def _read_cache_artifact(self, cache_path: Path) -> CompiledUniverse | None:
        """Load a cached artifact, or return None if it is unusable.

        Defensive by design: a corrupt or oversized artifact is a cache miss, not a
        crash. The level-identity guard deliberately lives at the CALL SITE, outside
        this try — a mislabelled artifact is a provenance failure, not a miss.
        """

        try:
            cache_size = cache_path.stat().st_size
            if cache_size > MAX_CACHE_FILE_SIZE:
                logger.warning(
                    "Cache file exceeds size limit (%d bytes > %d bytes)",
                    cache_size,
                    MAX_CACHE_FILE_SIZE,
                )
                return None
            return CompiledUniverse.load_from_cache(cache_path)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Failed to load cached universe from %s: %s", cache_path, exc)
            return None

    def _cache_artifact_path(self, config_dir: Path, primary_level: str) -> Path:
        """Return the cache artifact path for a pack compiled at ``primary_level``.

        One artifact per level. There is deliberately no default for
        ``primary_level``: a pack-wide ``universe.msgpack`` is what let a request
        for one level be served another level's projection, and a default would
        quietly reintroduce it.
        """

        return self._cache_directory_for(config_dir) / f"universe-{primary_level}.msgpack"

    def _prepare_cache_directory(self, cache_dir: Path) -> None:
        """Ensure the cache directory exists and is writable."""

        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:  # pragma: no cover - defensive
            raise RuntimeError(f"Unable to create cache directory at {cache_dir}: {exc}") from exc

        if not cache_dir.is_dir():
            raise RuntimeError(f"Cache path {cache_dir} exists but is not a directory")

        if not os.access(cache_dir, os.W_OK):
            raise RuntimeError(f"Cache directory {cache_dir} is not writable")

    def _compute_config_hash(self, declarations: DeclarationStore) -> str:
        """Hash the normalized documents actually consumed by this compilation."""
        digest = hashlib.sha256()
        for path, source in declarations.document_text.items():
            normalized = yaml.safe_dump_all(yaml.safe_load_all(source), sort_keys=True)
            digest.update(str(path.relative_to(declarations.experiment_dir)).encode("utf-8"))
            digest.update(normalized.encode("utf-8"))
        return digest.hexdigest()

    def _compute_provenance_id(
        self,
        *,
        config_hash: str,
        experiment_dir: str,
        compiler_version: str,
        source_digest: str,
        python_version: str,
        torch_version: str,
        pydantic_version: str,
    ) -> str:
        """Compute full provenance ID including all dependencies.

        Cache validity includes this ID so compiler and dependency changes cannot
        reuse an artifact compiled under different executable provenance.
        """
        payload = "|".join(
            [
                config_hash,
                experiment_dir,
                compiler_version,
                source_digest,
                python_version,
                torch_version,
                pydantic_version,
            ]
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _package_root() -> Path:
        """The directory holding the townlet source this compiler was imported from."""
        import townlet

        return Path(townlet.__file__).resolve().parent

    def _compute_package_source_digest(self) -> str:
        """SHA-256 over every ``.py`` file of the townlet package (relative path + bytes).

        Robust where a git sha is not: it moves on an uncommitted edit, stays put on a
        commit that touches no source, and works for an installed (non-git) package.
        The whole package, not only ``universe/``: the artifact embeds the products of
        config DTOs, VFS, effects and substrate code. Measured at ~7 ms for the tree.
        """
        root = self._package_root()
        digest = hashlib.sha256()
        for source in sorted(root.rglob("*.py")):
            digest.update(source.relative_to(root).as_posix().encode("utf-8"))
            digest.update(b"\0")
            digest.update(source.read_bytes())
        return digest.hexdigest()

    def _get_git_sha(self) -> str:
        """HEAD of the repository holding the townlet source, independent of the cwd.

        Recorded on the artifact as ``compiler_git_sha``; it is not a cache input (the
        source digest is), so a non-git install records "unknown" without thrashing.
        """
        import subprocess

        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=self._package_root(),
                capture_output=True,
                text=True,
                check=True,
            )
            return result.stdout.strip()
        except OSError, subprocess.CalledProcessError:
            return "unknown"
