"""UniverseCompiler implementation (see stages.CompilationStage for the pipeline order)."""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

import msgpack  # type: ignore[import]
import numpy
import pydantic_core
import pyparsing
import yaml

from townlet.config.arena_config import BoxZone, GridArena
from townlet.config.rules_config import effective_rule_sources
from townlet.effects.catalog import EffectCatalog
from townlet.effects.schema import CommandNode
from townlet.identity import identity
from townlet.substrate.base import SpatialSubstrate
from townlet.substrate.factory import SubstrateFactory
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.declarations import DeclarationStore
from townlet.universe.dto import UniverseMetadata
from townlet.universe.dto.group_table import derive_group_table
from townlet.universe.dto.token_spec import degraded_lines, identity_keys
from townlet.universe.error_codes import ErrorCode
from townlet.universe.families import (
    LEVEL_ARENA,
    FamilyHashes,
    HashContext,
    effective_values,
    encode_declarations,
    level_hashes,
    pack_hashes,
    scope_values,
)
from townlet.universe.parsed_pack import ParsedLevel, ParsedPack
from townlet.universe.token_hashes import (
    compute_observation_schema_hash,
    compute_token_layout_hash,
    compute_token_type_schema_hash,
)
from townlet.vfs.history import collect_history_requirements
from townlet.vfs.limits import check_history_storage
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
from .compilers.artifact import pack_registry_variables, require_declaration, require_product
from .compilers.effects import EffectCompileError, EffectsCompiler, level_command_prefixes
from .compilers.expressions import CheckedExpressions, expression_origin, resolve_expressions
from .compilers.functions import pack_programs
from .compilers.legality import lower_legality
from .compilers.metadata import SCHEMA_VERSION, MetadataCompiler
from .compilers.movement import compile_movement, refuse_aspatial_movement, validate_movement
from .compilers.observation import ObservationCompiler, declared_traits
from .compilers.practice import lower_candidate, lower_practice
from .compilers.rewards import lower_rewards
from .compilers.terminals import lower_terminals
from .compilers.vfs import VFSCompiler, compile_item_spawn_conditions
from .errors import CompilationError, CompilationErrorCollector, CompilationMessage, refused_writes
from .loaders.preflight import validate_config_dir
from .pipeline import CompiledLevelBundle, SharedCompilerArtifacts
from .source_map import SourceMap, locate, variable_location_key
from .stages import CompilationStage
from .validation.limits import (
    MAX_CACHE_FILE_SIZE,
    validate_pack_limits,
)
from .validation.references import build_symbol_table, resolve_references
from .validation.semantics import grid_zone_error, validate_level_actions, validate_pack_semantics

logger = logging.getLogger(__name__)

COMPILER_VERSION = "0.3.1"


def _write_ref_location(ref: tuple[str, str | int, int], raw: ParsedPack, level_name: str) -> str:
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


def _write_order_message(refusal: WriteOrderRefusal, raw: ParsedPack, level_name: str) -> str:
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
            f"Set `clamp: null`. For a limit on the total, declare bounds on `{refusal.target}`."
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
        "Use `additive_delta` with value `-c`, or give each a numeric `priority`."
    )


class UniverseCompiler:
    """Entry point for compiling config packs into CompiledUniverse artifacts."""

    def __init__(self) -> None:
        self.source_map: SourceMap | None = None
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

    def compile(self, experiment_dir: Path, *, use_cache: bool = True, write_cache: bool = True) -> CompiledUniverse:
        """Compile every level of a pack, optionally reading but never writing when write_cache is false."""
        return self._compile_declarations(self._preflight(experiment_dir), use_cache=use_cache, write_cache=write_cache)

    def _preflight(self, experiment_dir: Path) -> DeclarationStore:
        """Capture the declarations used for level selection, provenance and lowering."""
        self.source_map = None
        self._log_stage(CompilationStage.PREFLIGHT)
        experiment_dir = Path(experiment_dir).resolve()
        self.config_pack_path = experiment_dir

        validate_config_dir(experiment_dir)

        # Discover and parse the YAML before checking the cache. The fingerprint
        # and the declaration comparison both use this same snapshot.
        declarations = DeclarationStore.discover(experiment_dir)
        self.source_map = declarations.source_map
        return declarations

    def _compile_declarations(self, declarations: DeclarationStore, *, use_cache: bool, write_cache: bool) -> CompiledUniverse:
        experiment_dir = declarations.experiment_dir

        # Optional cache fast-path. The artifact is content-addressed: its file name is
        # derived from the provenance of everything it depends on, one file per pack.
        config_hash, provenance_id = self._build_cache_fingerprint(declarations)
        cache_path = self.cache_artifact_path(experiment_dir, provenance_id)

        if use_cache and cache_path.exists():
            cached = self._read_cache_artifact(cache_path)
            if cached is not None:
                staleness = self._snapshot_staleness(cached, declarations, config_hash, provenance_id)
                if not staleness:
                    logger.info("Loading compiled universe from cache: %s", cache_path)
                    return cached
                logger.info("Cache stale for %s (%s); recompiling.", cache_path, "; ".join(staleness))

        self._log_stage(CompilationStage.PARSE)
        raw = ParsedPack.from_declarations(declarations)
        # Discovery retains source marks outside authored mapping keys;
        # the typed declaration products never receive metadata fields.
        source_map = declarations.source_map

        self._log_stage(CompilationStage.LIMITS)
        validate_pack_limits(raw, experiment_dir, source_map)

        self._log_stage(CompilationStage.SEMANTICS)
        substrates = self._build_substrates(raw)
        validate_pack_semantics(raw, experiment_dir, source_map)
        arena_errors = CompilationErrorCollector(stage=CompilationStage.SEMANTICS.label)
        for name, level in raw.levels.items():
            location = locate(source_map, f"levels/{name}/arena", f"{experiment_dir}/levels/{name}/arena.yaml:1")
            validate_level_actions(level, substrates[name], raw, location, arena_errors)
        refuse_aspatial_movement(raw, arena_errors)
        arena_errors.check_and_raise()

        self._log_stage(CompilationStage.SYMBOLS)
        symbol_table = build_symbol_table(raw, source_map)

        self._log_stage(CompilationStage.RESOLVE)
        resolve_references(raw, symbol_table, experiment_dir, source_map)
        checked = resolve_expressions(raw, source_map)
        self._resolve_presentation(raw, source_map)

        from townlet.universe.validation.static_access import validate_static_write_targets

        validate_static_write_targets(raw, source_map, checked.target_types())
        movement_errors = CompilationErrorCollector(stage=CompilationStage.RESOLVE.label)
        validate_movement(raw, substrates, movement_errors)
        movement_errors.check_and_raise()

        temporal_supported = raw.stratum.stratum.temporal_support == "enabled"

        self._log_stage(CompilationStage.SHARED)
        try:
            shared_artifacts = self._stage_6_prepare_shared_artifacts(
                raw,
                temporal_supported=temporal_supported,
                checked=checked,
            )
        except (CircularDependencyError, VariableExpressionError) as exc:
            # A variable's refusal is located at its declaration.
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

        shared_profiles = shared_artifacts.compiled_vfs_profiles
        shared_sources = expression_sources((shared_profiles.global_profile, shared_profiles.agent_profile))
        pack_programs(raw.function_library, shared_sources)
        effect_expressions = {key: expr for key, expr in checked.sites.items() if key.startswith("effects:")}
        effect_commands = {key: nodes for key, nodes in checked.commands.items() if key.startswith("effects:")}
        try:
            compiled_effect_catalog = self._effects_compiler.lower_catalog(
                shared_artifacts.effect_metadata,
                self._effects_compiler.build_symbols(
                    collections=raw.groups.collections,
                    variables=pack_registry_variables(raw),
                    compiled_vfs_profiles=shared_profiles,
                    expressions=shared_sources,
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
        self._log_stage(CompilationStage.LEVELS)
        try:
            level_bundle = self._stage_7_compile_levels(
                raw,
                experiment_dir,
                substrates=substrates,
                compiled_vfs_profiles=shared_profiles,
                effect_metadata=compiled_effect_catalog,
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

        self._log_stage(CompilationStage.EMIT)
        if use_cache:
            current = DeclarationStore.discover(experiment_dir)
            if (
                current.document_text != declarations.document_text
                or current.level_names != declarations.level_names
                or current.config_mtime != declarations.config_mtime
            ):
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
            pack_hashes(raw.family_values, HashContext(checked.sites, checked.pack_operands, None, None, {})),
        )
        return compiled

    def _resolve_presentation(self, raw: ParsedPack, source_map: SourceMap) -> None:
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
        env = raw.groups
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
        raw: ParsedPack,
        *,
        temporal_supported: bool,
        checked: CheckedExpressions,
    ) -> SharedCompilerArtifacts:
        """Stage 6 – build shared schemas (VFS) and compile effects catalog."""
        compiled_vfs_profiles = self._vfs_compiler.compile_profiles(raw.variables, checked.sites)

        # Every history ring either profile reads, at its deepest lag. The profile
        # compile above has already refused any temporal call the runtime cannot serve.
        vfs_history_spec = collect_history_requirements(compiled_vfs_profiles.global_profile, compiled_vfs_profiles.agent_profile)

        errors = CompilationErrorCollector(stage=CompilationStage.SHARED.label)
        for name, level in raw.levels.items():
            for key, depth in vfs_history_spec.items():
                try:
                    check_history_storage(key, level.run.identity.worlds, depth)
                except ValueError as exc:
                    errors.add(
                        f"Level {name!r}: {exc}",
                        code=ErrorCode.CONFIG_LIMIT_EXCEEDED,
                        location=locate(raw.source_map, f"levels/{name}/run:identity.worlds"),
                    )
        errors.check_and_raise()
        return SharedCompilerArtifacts(
            compiled_vfs_profiles=compiled_vfs_profiles,
            effect_metadata=self._effects_compiler.effect_metadata(raw.effects),
            vfs_history_spec=vfs_history_spec,
        )

    @staticmethod
    def _build_substrates(raw: ParsedPack) -> dict[str, SpatialSubstrate]:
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
        raw: ParsedPack,
        experiment_dir: Path,
        *,
        substrates: dict[str, SpatialSubstrate],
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

        universe_metadata = self._metadata_compiler.build_universe_metadata(
            raw,
            all_levels,
            experiment_dir=experiment_dir,
            config_hash=config_hash,
            config_mtime=config_mtime,
            provenance_id=provenance_id,
        )

        vfs_evaluation_marks = self._vfs_compiler.derive_evaluation_marks(raw.variables)

        return CompiledLevelBundle(
            all_levels=all_levels,
            universe_metadata=universe_metadata,
            vfs_evaluation_marks=vfs_evaluation_marks,
        )

    def _compile_level(
        self,
        raw: ParsedPack,
        level_name: str,
        level: ParsedLevel,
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
            level.settings.enabled_actions,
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
        brain = raw.brain_for_level(level)
        vfs_variables = self._vfs_compiler.build_runtime_variables(
            raw.variables,
            affordances=[affordance.name for affordance in level.affordances.affordances],
            deployed=level.settings.enabled_affordances,
        )

        # The token observation artifact IS the compiler's observation product
        # (unit-3 Task-10 cut). It is built BEFORE `observation_schema_hash`, which
        # is now computed over it (token-obs spec §5) and enters slot 2 of the
        # VFS identity alongside the action, state and dynamics products.
        # Token-spec refusals (exposure, capacity, identity) leave the observation
        # compiler as located LEVELS-stage CompilationErrors with their error code.
        group_table = derive_group_table(
            declarations=raw.groups, affordances=level.affordances, items_catalog=raw.items, compiled_vfs_profiles=compiled_vfs_profiles
        )
        token_spec, token_advisories, binding_degradations = self._observation_compiler.build_token_spec(
            substrate,
            level.affordances,
            group_table,
            effect_metadata,
            vfs_variables,
            # The level's effective brain determines whether the token identity check applies.
            brain,
            arena=level.arena,
            traits=declared_traits(raw.variables, raw.effects, level.affordances, raw.groups),
            enabled_affordances=level.settings.enabled_affordances,
            partial_vision=level.settings.active_vision == "partial",
            level_name=level_name,
            source_map=raw.source_map,
        )
        token_type_schema_hash = compute_token_type_schema_hash(token_spec)
        layout_hash = compute_token_layout_hash(token_spec)
        for line in degraded_lines(binding_degradations):
            logger.warning("[%s] %s", level_name, line)

        observation_schema_hash = compute_observation_schema_hash(token_spec)
        assert compiled_vfs_profiles is not None and compiled_vfs_profiles.item_profiles is not None
        variable_schema_hash = compute_variable_schema_hash(vfs_variables, compiled_vfs_profiles.item_profiles)
        sources = expression_sources((compiled_vfs_profiles.global_profile, compiled_vfs_profiles.agent_profile))
        movement = compile_movement(raw, level, tuple(action.name for action in runtime_action_space.actions), sources)
        try:
            transition_schedule = lower_transition_schedule(
                runtime_action_space=runtime_action_space,
                level=level,
                level_name=level_name,
                vfs_variables=vfs_variables,
                expression_profiles=(compiled_vfs_profiles.global_profile, compiled_vfs_profiles.agent_profile),
                checked=checked.levels[level_name],
                movement=movement,
            )
        except VTCWriteRefusalError as exc:
            raise refused_writes(exc, raw.source_map) from exc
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

        level_expressions = dict(checked.levels[level_name])
        terminal_program = lower_terminals(level, level_expressions)
        reward_program = lower_rewards(raw, level_name, terminal_program, source_map=raw.source_map)
        hashes = level_hashes(
            level_values,
            HashContext(
                checked.sites,
                checked.levels[level_name],
                level_name,
                transition_schedule,
                reward_program.written_as,
            ),
        )
        level_commands = {key: nodes for key, nodes in checked.commands.items() if key.startswith(level_command_prefixes(level_name))}
        interactions = self._effects_compiler.lower_interactions(
            level_name,
            level.affordances.affordances,
            raw.items,
            raw.actions.actions.custom_actions,
            self._effects_compiler.build_symbols(
                collections=raw.groups.collections,
                variables=vfs_variables,
                compiled_vfs_profiles=compiled_vfs_profiles,
                expressions=sources,
                time_enabled=raw.stratum.stratum.temporal_support == "enabled",
            ),
            source_map=raw.source_map,
            checked=level_expressions,
            commands=level_commands,
            catalog=effect_metadata,
        )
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
            settings=level.settings,
            substrate=substrate,
            level_expressions=level_expressions,
            level_commands=level_commands,
            interactions=interactions,
            execution_limits=checked.execution_limits,
            spawn_program=spawn_program,
            terminal_program=terminal_program,
            legality_program=legality,
            reward_program=reward_program,
            practice_program=lower_practice(level, level_expressions, raw.variables),
            candidate_program=lower_candidate(level, level_expressions),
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
            _group_table=group_table,
            token_spec=token_spec,
            token_type_schema_hash=token_type_schema_hash,
            layout_hash=layout_hash,
            token_advisories=token_advisories,
            binding_degradations=binding_degradations,
            identity_keys=identity_keys(token_spec),
        )

    def _stage_8_emit_artifact(
        self,
        raw: ParsedPack,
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
            source_map=raw.source_map,
            _family_values=raw.family_values,
            _family_hashes=hashes,
            _compiled_vfs_profiles=compiled_vfs_profiles,
            _compiled_effect_catalog=compiled_effect_catalog,
            _effect_expressions=effect_expressions,
            _effect_commands=effect_commands,
            _vfs_history_spec=vfs_history_spec or None,
            _vfs_evaluation_marks=vfs_evaluation_marks,
            experiment_dir=experiment_dir,
            _all_levels=all_levels,
        )
        if write_cache:
            # A failed cache write fails the compile. The user asked for an artifact;
            # reporting success while writing nothing hides the failure (a downgraded
            # logger.warning the CLI never displayed).
            try:
                cache_dir = self._cache_directory_for(experiment_dir)
                self._prepare_cache_directory(cache_dir)
                compiled.save_to_cache(cache_path)
                # One artifact per pack: every superseded one, including the per-level
                # files of earlier compilers, is removed so `inspect` has one to read.
                for superseded in cache_dir.glob("universe-*.msgpack"):
                    if superseded != cache_path:
                        superseded.unlink()
            except Exception as exc:
                raise CompilationError(
                    stage=CompilationStage.EMIT.label,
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
        """Return ``(config_hash, provenance_id)`` for the discovered pack.

        ``config_hash`` is the pack's content (two identical packs share it). The
        provenance carries everything else an artifact depends on: the resolved pack
        path (an artifact copied with its pack belongs to the source, not the copy), the
        bytes of the townlet source tree (an uncommitted compiler edit moves it; a commit
        that touches no source does not), and the interpreter/dependency versions.
        """
        config_hash = declarations.config_hash()
        versions = self._metadata_compiler.provenance_versions()
        provenance = identity(
            {
                "config_hash": config_hash,
                "experiment_dir": str(declarations.experiment_dir.resolve()),
                "compiler_version": versions["compiler_version"],
                "source_digest": self._compute_package_source_digest(),
                "python": versions["python_version"],
                "torch": versions["torch_version"],
                "pydantic": versions["pydantic_version"],
                "pydantic_core": pydantic_core.__version__,
                "pyyaml": yaml.__version__,
                "pyparsing": pyparsing.__version__,
                "numpy": numpy.__version__,
                "msgpack": msgpack.__version__,
            }
        )
        return config_hash, provenance

    def cache_staleness(self, compiled: CompiledUniverse, config_dir: Path) -> list[str]:
        """Say why ``compiled`` no longer matches the pack at ``config_dir``; empty when fresh.

        The single freshness rule, shared by the compile cache fast-path and ``inspect``:
        the artifact must have been compiled from this pack path, with this pack content
        and executable provenance, its declarations must agree with the pack, and
        no pack file may be newer than the compile.
        """
        config_dir = Path(config_dir).resolve()
        if not config_dir.is_dir():
            return [f"source pack {config_dir} does not exist"]
        try:
            declarations = DeclarationStore.discover(config_dir)
            config_hash, provenance_id = self._build_cache_fingerprint(declarations)
            return self._snapshot_staleness(compiled, declarations, config_hash, provenance_id)
        except CompilationError as exc:
            return [str(exc)]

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
            reasons.append("compiler provenance changed (pack path, townlet source, compiler, Python or dependency version)")
        for field, expected in self._metadata_compiler.provenance_versions().items():
            if getattr(meta, field) != expected:
                reasons.append(f"metadata.{field} differs from current compiler provenance ({expected})")
        if meta.config_mtime < declarations.config_mtime:
            reasons.append("a pack file was modified after compile")
        if not reasons:
            try:
                self._check_cached_declarations(compiled, declarations)
            except ValueError as exc:
                reasons.append(str(exc))
        return reasons

    @staticmethod
    def _check_cached_declarations(compiled: CompiledUniverse, declarations: DeclarationStore) -> None:
        """Compare the declarations themselves, including fields outside the runtime hashes."""

        def check_origins(expressions: dict[str, Expr]) -> None:
            # Only a matching current pack can verify recorded locations.
            for site, expr in expressions.items():
                stored = expr.origin
                expected = expression_origin(declarations.source_map, declarations.experiment_dir, site)
                require_product(
                    (stored.path, stored.line, stored.column, stored.pointer),
                    (expected.path, expected.line, expected.column, expected.pointer),
                    field_name=f"{site}.origin",
                )

        if compiled.all_levels.keys() != set(declarations.level_names):
            raise ValueError("Compiled universe cache levels disagree with the pack")
        parsed, _ = declarations.load()
        pack = scope_values(parsed, None)
        require_declaration(
            encode_declarations(compiled.family_values, frozenset(), level=False),
            encode_declarations(pack, frozenset(), level=False),
            field_name="pack",
        )
        check_origins(compiled.effect_expressions)
        for name, cached in compiled.all_levels.items():
            level = scope_values(parsed, name)
            arena = LEVEL_ARENA.read(level)
            if arena is not None and isinstance(grid := arena.arena, GridArena):
                # Only expand source boxes inside the already validated artifact's grid.
                if cached.arena is None or not isinstance(cached.arena.arena, GridArena) or grid.sizes != cached.arena.arena.sizes:
                    raise ValueError(f"Compiled universe cache grid for {name!r} disagrees with the pack")
                for zone in grid.zones.values():
                    if isinstance(zone, BoxZone) and (error := grid_zone_error(grid, zone.box)):
                        raise ValueError(f"Grid zone for {name!r} {error}")
            values, replacements = effective_values(pack, level)
            require_declaration(
                encode_declarations(cached.family_values, cached.replacements, level=True),
                encode_declarations(values, replacements, level=True),
                field_name=f"all_levels.{name}",
            )
            check_origins(cached.level_expressions)
        if (
            compiled.source_map.origins != declarations.source_map.origins
            or compiled.source_map.fragment_order != declarations.source_map.fragment_order
        ):
            raise ValueError("Compiled source_map disagrees with the pack's declaration or ordering origins")

    def _cache_directory_for(self, config_dir: Path) -> Path:
        """Return the cache directory path for a config pack."""

        return config_dir / ".compiled"

    def _read_cache_artifact(self, cache_path: Path) -> CompiledUniverse | None:
        """Load a cached artifact, or return None if it is unusable.

        Defensive by design: a corrupt or oversized artifact is a cache miss, not a
        crash.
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

    def cache_artifact_path(self, config_dir: Path, provenance_id: str) -> Path:
        """Return the content-addressed cache artifact path for a pack.

        One artifact per pack, named by its provenance. The artifact holds no level
        projection, so no request for one level can be served another level's view.
        """

        return self._cache_directory_for(config_dir) / f"universe-{provenance_id[:16]}.msgpack"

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
