"""Immutable CompiledUniverse artifact with multi-level support (v2.1)."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import msgpack  # type: ignore[import]
import torch

from townlet.config.actions_config import ActionsConfig
from townlet.config.affordances_v2_config import AffordancesV2Config
from townlet.config.arena_config import ArenaConfig
from townlet.config.bars_v2_config import BarsV2Config
from townlet.config.brain_config import BrainConfig
from townlet.config.curriculum_config import AuthoredCurriculumConfig, CurriculumConfig
from townlet.config.drive_config import DriveConfig
from townlet.config.environment_config import EnvironmentConfig
from townlet.config.evaluation_config import EvaluationConfig
from townlet.config.experiment_config import ExperimentConfig
from townlet.config.exploration_policy import ResolvedExplorationPolicy, resolve_exploration_policy
from townlet.config.items_config import ItemsAppearanceConfig, ItemsCatalogConfig
from townlet.config.learner_config import LearnerConfig
from townlet.config.presentation_config import PresentationConfig
from townlet.config.rules_config import RulesConfig
from townlet.config.run_config import RunConfig
from townlet.config.stratum_config import StratumConfig
from townlet.config.variables_config import VariablesConfig
from townlet.effects.catalog import EffectCatalog
from townlet.effects.programs import LevelInteractions
from townlet.effects.schema import CommandNode
from townlet.identity import identity
from townlet.substrate.base import SpatialSubstrate
from townlet.substrate.factory import SubstrateFactory
from townlet.universe.ast_codec import (
    decode_commands,
    encode_ast,
    encode_commands,
    encode_expr,
)
from townlet.universe.clocks import collect_clock_periods
from townlet.universe.compilers.legality import CompiledLegality, lower_legality
from townlet.universe.compilers.rewards import CompiledRewards, lower_rewards
from townlet.universe.compilers.terminals import CompiledTerminals, lower_terminals
from townlet.universe.dto import (
    ActionMetadata,
    ActionSpaceMetadata,
    AffordanceMetadata,
    MeterMetadata,
    RuntimeAction,
    RuntimeActionSpace,
    UniverseMetadata,
)
from townlet.universe.dto.token_spec import (
    EFFECT_SCOPE_VOCABULARY,
    MAX_POSITION_RANK,
    TOKEN_TRANSPORT_VERSION,
    TOKEN_TYPE_ROSTER,
    MeterDeclaration,
    SlotBinding,
    TokenContext,
    TokenSpec,
    TokenTypeSchema,
)
from townlet.universe.families import (
    FamilyHash,
    FamilyHashes,
    FamilyValues,
    HashContext,
    OptionalConfig,
    RequiredConfig,
    Role,
    Scope,
    artifact_family_fields,
    checkpoint_fields,
    decode_families,
    encode_families,
    level_hashes,
    pack_hashes,
    resume_gate_hash,
    scoped_families,
)
from townlet.universe.raw_configs_v21 import CurriculumLevel, RawConfigsV21
from townlet.universe.source_map import SourceMap
from townlet.universe.token_hashes import (
    compute_observation_schema_hash,
    compute_token_layout_hash,
    compute_token_type_schema_hash,
)
from townlet.vfs.history import collect_history_requirements
from townlet.vfs.namespace import expression_sources
from townlet.vfs.profiles import CompiledGlobalProfile
from townlet.vfs.schema import VariableDef
from townlet.vfs.schema_hashes import (
    compute_action_schema_hash,
    compute_expression_schema_hash,
    compute_variable_schema_hash,
    compute_vfs_hash,
)
from townlet.vfs.transition_schedule import (
    VTCTransitionSchedule,
    lower_transition_schedule,
)
from townlet.world.expression.checked import Expr, Origin

if TYPE_CHECKING:
    from townlet.config.world_roster import WorldRosterDeclaration

# 1.17: every compiled `ObservationField` carries a required `feature` (and `feature_ref` for
# meters) from `townlet.universe.dto.observation_feature`; the runtime dispatches on it instead
# of on field names (WS-4 unit 4). No pack changes for this cut, so no config fingerprint moves;
# a pre-cut cache would deserialize into a DTO that now requires `feature` and fail obscurely —
# the bump makes it the "recompile" error instead.
# 1.20: UniverseMetadata dropped the never-computed economics fields
# (max_sustainable_income, total_affordance_costs, economic_balance — hardcoded 0.0 since
# introduction). A 1.19 cache's metadata payload carries the extra keys and would fail
# UniverseMetadata(**payload) obscurely; the bump makes it the "recompile" error instead.
# 1.21: the artifact gains the `token_spec` block (unit 3 Task 7) with its two hashes —
# `token_type_schema_hash` (transfer contract) and `layout_hash` (flat-net contract) — and
# `token_advisories`, ALONGSIDE the unchanged observation_spec family (the swap is Task 10).
# The new fields are required in the payload, so a 1.20 cache would fail from_dict on a
# missing-field error naming one key; the bump makes it the "recompile" error instead.
# 1.22: THE CUT (unit 3 Task 10). The `observation_spec`, `observation_activity`,
# `vfs_observation_fields`, `vfs_observation_spec` and `effect_observation_slots` blocks are
# DELETED and the `token_spec` block is the artifact's only observation product;
# `observation_schema_hash` is REDEFINED over the TokenSpec (token-obs spec §5) and therefore
# `vfs_hash` moves on every pack. A 1.21 cache describes an entirely
# different observation ABI whose stored hashes would silently mis-gate a checkpoint; the bump
# makes it the "recompile the config pack" error.
# 1.23: meter token payloads replace their hard-coded minmax identity with the meter's required
# bounded two-lane normalization contract. The meter payload schema and every recursive effect
# target signature therefore change. A 1.22 cache describes a different token row width and
# normalization identity; refuse it as a stale artifact instead of attempting to interpret it.
# 1.24: each level persists the compiler-owned meter declarations consumed by the live
# publisher, and the compiled effect catalog persists its exact per-scope active-effect
# budget. A 1.23 cache would force runtime token binding authority to be reconstructed by
# joining source configs again; refuse it instead of retaining a second source of truth.
# 1.25: per-level compiled products exist only in `all_levels`. The duplicate top-level
# primary-level projection is deleted, including its token/action/VFS products, metadata,
# optimization data, advisories, and level-config hashes. A 1.24 artifact carries two
# independently mutable authorities, so it must be refused rather than translated.
# 1.26: TokenSpec serialization is the compact dynamic transport. Required rank and
# transport versions plus schema-owned fixed context tables replace binding-local static
# signatures. A 1.25 token payload is a different artifact and is refused before any
# nested token interpretation.
# 1.27: variable-element bindings carry their required typed scope. Scope is no longer
# inferred from filler-reference spelling; 1.26 bindings lack this execution authority.
# 1.29: static permissions are required on registry definitions and every compiled
# global, agent and qualified item variable. Older artifacts have no policy authority.
# 1.30: `evaluation_mode` and `debug_logging` are deleted from the compiled VFS profiles;
# mark-and-sweep is the only evaluator. A 1.29 cache of a pack that still declares them
# would load without the parse refusal, so it is refused as stale.
# 1.31: the zone/group scopes, the sparse-pair and dynamic-variable modes and the inert
# `num_affordances` extent are deleted from the compiled products.
# 1.32: `variable_schema_hash` (slot 1 of `vfs_hash`) binds `shape`, `initial_value`,
# `initial_value_mode` and `initial_value_params`. The cache is keyed on source config
# hash and mtime, so a 1.31 artifact of an unchanged pack would serve the old
# `vfs_hash`; refuse it as stale.
# 1.33: each level persists its `items_appearance` spawn rules. A 1.32 artifact has no such
# block, so a cache hit served an item-less world; the cache key does not move for an
# unchanged pack, so the bump is what refuses it.
# 1.35: `vfs_hash` gains a fifth term — the canonical global/agent expression programs
# (`compute_expression_schema_hash`) — and `variable_schema_hash` binds `semantic_type`,
# `exposed_to` and the complete normalization (VFS round-2 F5: expression text and
# semantic_type entered no checkpoint-gated hash). The artifact also carries the required
# pack-scope `variables_hash`, the canonical content of the discovered `variables`
# declaration. The cache key does not move for an unchanged pack, so a 1.34 artifact
# would serve the old `vfs_hash` and lack the new field; refuse it as stale.
# 1.36: the pair/message/agent_private scopes, the `extents` block, `message_token` and
# `UniverseMetadata.num_message_slots` are deleted (VFS WP15). The variable_element scope
# one-hot falls 7 -> 4 lanes, so its row width and the token type schema change; a 1.35
# artifact of an unchanged pack would serve the old layout, so it is refused as stale.
# 1.37: the for_each `radius` field is deleted with the `nearby_agents` collection (S1: no
# other agent shares an agent's world). Serialized command nodes lose the key; a 1.36
# artifact carries it and is refused as stale.
# 1.38: two dead features leave the artifact. The effects `reduce` command is deleted (no
# declared path is typed `list` or `tensor`, so it never compiled from a pack): serialized
# command nodes lose the five `reduce_*` keys. The affordance identity loses its spawn-target
# lanes (`spawn_target_target` / `spawn_target_index_zero`): a constant spawn target refuses
# at compile, so `target` was the only value and the lanes carried nothing beyond the
# `spawn_effect_*` write source. The affordance payload width and the token type schema
# hash move; a 1.37 artifact of an unchanged pack would serve both stale, so it is refused.
# 1.39: one spelling per reference (VFS round-2 S5). `effects_schema` and the dead
# `vfs_expression_schema` leave the artifact: the environment builds a command pipeline's
# namespace from the compiled roster (`Namespace.of_registry`), exactly as the compiler does.
# Hydrated command and spawn-predicate ASTs inline pure expression variables; a 1.38
# artifact carries the deleted fields and old spellings, so it is refused as stale.
# 1.40: two hashes join checkpoint identity (compiler re-review N5, 2026-10-31): the pack-scope
# `effects_hash` (canonical content of the `effects` declaration, None without one) and each
# level's `items_appearance_hash` (canonical spawn rules, None without a declaration). Both
# are required on load; a 1.39 artifact lacks them and is refused as stale.
# 1.42 requires the current roster-bound effective view. Older native formats
# describe a different policy contract and must be recompiled from authoring.
# 1.43 binds natural meter recovery into each level’s compiled transition identity.
# 1.44 stores the selected base brain with each level so runtime identity follows the level in use.
# 1.45 stores unit-scale Continuous2D actions and rank-specific direction declarations.
# 1.46 stores exact Continuous2D cardinal vectors and checks GridND clamp action sets.
# 1.47 validates grid action sets under per-axis sticky movement.
# 1.48 binds labels to compiled actions and requires usable stratum vision support.
# 1.49 carries pack brain authoring and per-level replacement declarations for standalone identity checks.
# 1.50 drops the brain-side copies of training-declared learner parameters and adds replay geometry refusals.
# 1.51 merges the reward ledger: typed drive provider blocks (RND/adaptive fields required) and the reward-arithmetic magnitude cap.
# 1.59 combines one home per fact (1.53-1.58: replay, evaluation, encoder and option-layer shapes)
# with compiler step 0 (1.52: the level optimization data product removed).
# 1.60 derives authored fields from the declaration registry and transports every registered family.
# 1.61 carries independent learner, run and evaluation declarations.
# 1.62 transports checked trees and derives command programs without parsing.
# 1.63 stores each action expression once, under its named write site.
# 1.64 merges the brain encoder/memory/head slots (brain slots' 1.62) with 1.63.
# 1.65 defines level arenas and rebuilds one substrate per level on decode.
# 1.66 binds structural identities and independently rebuilt runtime products.
# 1.67 transports the authored clock reference, not its resolved period.
# 1.72 binds checked expression axes.
# 1.73 drops environment graphs, custom action defaults and inert interaction stages
# from the serialized declarations. The derived affordance programs shrink, not the token schema.
# 1.75 drops drive composition and the unused extrinsic strategies and shaping types from the drive declaration.
# 1.76 adds the expression functions completed, interacted and fraction, measures the
# affordance geometry functions with the substrate (their metric argument is deleted), and the
# profile read contexts carry this step's interactions and the meter bounds: variables_hash moves.
# 1.77 carries each level's compiled reward program (reward_program), lowered from its drive, and
# drops the authored terminal's reward from the terminal program, which now only decides winners.
# 1.78 declares the drive as authored extrinsic and shaping terms with an intrinsic weight
# expression; the drive's terminal_rewards and their checked expression sites are gone.
# 1.79 admits potential shaping terms (kind: potential); a reward program with one carries the
# level learner's gamma, which the load-time re-lowering checks against the stored learner.
# 1.80 stores whether a checked expression reads an affordance-scope variable as its own
# affordance's row (each read symbol and read context gains a field), and lowers a
# per-affordance initial value onto each level's affordance rows.
# 1.81 renames the content-named transition phases and replaces the pack-scope transition_rules
# family with rules, a level family with a pack default: each level stores its effective rules
# and its rules_hash.
# 1.82 stores each affordance's requires in the legality program, and the rule read context's
# carried requirements (a transition rule reads this step's actions and interactions).
# 1.83 stores curriculum.vision_range as null under global vision; only partial vision carries a radius.
# 1.84 stores each items_appearance rule's placement and schedule as tagged unions carrying only
# their mode's fields (a 1.83 rule carries every mode's fields, null where unused), and the rule
# names its schedule explicitly (null for the level-start batch only).
COMPILED_SCHEMA_VERSION = "1.84"

_UNIVERSE_PRODUCT_FIELDS: tuple[str, ...] = (
    "compiled_schema_version",
    "metadata",
    "compiled_vfs_profiles",
    "compiled_effect_catalog",
    "effect_expressions",
    "vfs_evaluation_marks",
    "experiment_dir",
    "all_levels",
    "authored_brain_hash",
)
"""Every top-level key ``to_dict`` writes. A payload with a key outside this set is a foreign or stale artifact."""

_LEVEL_PRODUCT_FIELDS = (
    "level_name",
    "level_expressions",
    "level_commands",
    "terminal_program",
    "legality_program",
    "reward_program",
    "token_spec",
    "token_type_schema_hash",
    "layout_hash",
    "action_metadata",
    "runtime_action_space",
    "action_schema_hash",
    "transition_graph_hash",
    "vfs_hash",
    "meter_metadata",
    "meter_declarations",
    "affordance_metadata",
    "observation_schema_hash",
    "vfs_variables",
    "variable_schema_hash",
    "token_advisories",
)
"""Every non-family key ``to_dict`` writes under ``all_levels``."""

REQUIRED_COMPILED_UNIVERSE_FIELDS = (*_UNIVERSE_PRODUCT_FIELDS, *artifact_family_fields(False))
COMPILED_LEVEL_FIELDS = (*_LEVEL_PRODUCT_FIELDS, *artifact_family_fields(True))


@dataclass(frozen=True)
class CompiledVFSProfiles:
    """Compiled VFS profiles (global, agent, item)."""

    global_profile: CompiledGlobalProfile | None = None
    # A compiled agent profile is a CompiledGlobalProfile: both compile through
    # VFSProfileCompiler.compile_profile (townlet/universe/compilers/vfs.py).
    agent_profile: CompiledGlobalProfile | None = None
    item_profiles: dict[str, Any] | None = None  # TODO: Add CompiledItemProfile type

    def __post_init__(self):
        # Make item_profiles immutable
        if self.item_profiles is None:
            object.__setattr__(self, "item_profiles", {})


@dataclass(frozen=True)
class CompiledUniverse:
    """Compiled universe representation with multi-level support."""

    # Public summary of the selected level. The complete compiled products live only
    # in `all_levels[metadata.primary_level]`.
    metadata: UniverseMetadata

    family_values: FamilyValues
    family_hashes: FamilyHashes
    all_levels: dict[str, CompiledUniverse.LevelMetadata]
    effect_expressions: dict[str, Expr]
    effect_commands: dict[str, tuple[CommandNode, ...]]

    experiment = RequiredConfig("experiment", ExperimentConfig)
    stratum = RequiredConfig("stratum", StratumConfig)
    environment = RequiredConfig("environment", EnvironmentConfig)
    actions = RequiredConfig("actions", ActionsConfig)
    pack_brain = RequiredConfig("brain", BrainConfig)
    _items = OptionalConfig("items", ItemsCatalogConfig)
    presentation = OptionalConfig("presentation", PresentationConfig)

    @property
    def items_catalog(self) -> ItemsCatalogConfig | None:
        items = self._items
        if items is None or not items.has_arena:
            return None
        return items

    # Compiled VFS profiles (experiment-level artifact)
    compiled_vfs_profiles: CompiledVFSProfiles | None = None

    # Pack-scoped effect programs (derived, not serialized)
    compiled_effect_catalog: EffectCatalog | None = None

    # Temporal history requirements for VFS expressions
    vfs_history_spec: dict[str, int] | None = None

    # Marks for which VFS expression variables are evaluated (for mark-and-sweep evaluation).
    # Derived from exposure (profile exposed_to, plus overlay observable), not observation
    # directly — the field is named for what it does (hamlet-df3a96bbac).
    vfs_evaluation_marks: dict[str, set[str]] | None = None
    # Format: {"global": {"day_count", "is_night"}, "agent": {"motivation"}}

    # Provenance
    experiment_dir: Path | None = None
    brain_hash = FamilyHash("brain_hash")
    pack_brain_hash = FamilyHash("pack_brain_hash")
    experiment_hash = FamilyHash("experiment_hash")
    stratum_hash = FamilyHash("stratum_hash")
    environment_hash = FamilyHash("environment_hash")
    actions_hash = FamilyHash("actions_hash")
    items_hash = FamilyHash("items_hash")
    variables_hash = FamilyHash("variables_hash")
    effects_hash = FamilyHash("effects_hash")

    @property
    def brain(self) -> BrainConfig:
        return self.get_level(self.metadata.primary_level).brain

    def resume_family_hashes_for_level(self, level_name: str) -> FamilyHashes:
        """Select the registered resume families, not launch settings."""
        level = self.get_level(level_name)
        return {
            field.key: (level.family_hashes if field.stored_at_level else self.family_hashes)[field.key]
            for level_scope in (False, True)
            for field in checkpoint_fields(level_scope)
            if field.role is Role.GATES_RESUME
        }

    def resume_hash_for_level(self, level_name: str) -> str:
        """Bind the native world to the registered resume families."""
        return resume_gate_hash(self.resume_family_hashes_for_level(level_name))

    @property
    def authored_brain_hash(self) -> str:
        digest = self.brain_hash
        assert digest is not None
        return digest

    @property
    def brain_forked(self) -> bool:
        """True when the compiled level's effective brain diverges from the pack baseline."""
        return self.pack_brain_hash is not None and self.pack_brain_hash != self.brain_hash

    @dataclass(frozen=True)
    class LevelMetadata:
        """Per-level metadata for multi-level compilation."""

        level_name: str
        family_values: FamilyValues
        family_hashes: FamilyHashes
        replacements: frozenset[str]
        level_expressions: dict[str, Expr]
        level_commands: dict[str, tuple[CommandNode, ...]]
        interactions: LevelInteractions
        spawn_program: ItemsAppearanceConfig | None
        terminal_program: CompiledTerminals
        legality_program: CompiledLegality
        reward_program: CompiledRewards
        # Derived from family_values and the variable declarations, never encoded directly.
        curriculum: CurriculumConfig

        substrate: SpatialSubstrate
        arena = OptionalConfig("arena", ArenaConfig)
        arena_hash = FamilyHash("arena_hash")

        brain = RequiredConfig("brain", BrainConfig)
        bars = RequiredConfig("bars", BarsV2Config)
        affordances = RequiredConfig("affordances", AffordancesV2Config)
        rules = OptionalConfig("rules", RulesConfig)
        drive = RequiredConfig("drive", DriveConfig)
        learner = RequiredConfig("learner", LearnerConfig)
        run = RequiredConfig("run", RunConfig)
        evaluation = RequiredConfig("evaluation", EvaluationConfig)
        items_appearance = OptionalConfig("items_appearance", ItemsAppearanceConfig)

        @property
        def brain_replaced(self) -> bool:
            return "brain" in self.replacements

        # The token observation artifact and its transfer/layout contracts.
        token_spec: TokenSpec
        token_type_schema_hash: str
        layout_hash: str
        action_metadata: ActionSpaceMetadata
        runtime_action_space: RuntimeActionSpace
        action_schema_hash: str
        transition_graph_hash: str
        transition_schedule: VTCTransitionSchedule
        vfs_hash: str
        meter_metadata: MeterMetadata
        meter_declarations: tuple[MeterDeclaration, ...]
        affordance_metadata: AffordanceMetadata
        observation_schema_hash: str
        vfs_variables: tuple[VariableDef, ...]
        variable_schema_hash: str
        drive_hash = FamilyHash("drive_hash")
        curriculum_hash = FamilyHash("curriculum_hash")
        bars_hash = FamilyHash("bars_hash")
        affordances_hash = FamilyHash("affordances_hash")
        learner_hash = FamilyHash("learner_hash")
        run_hash = FamilyHash("run_hash")
        evaluation_hash = FamilyHash("evaluation_hash")
        items_appearance_hash = FamilyHash("items_appearance_hash")
        token_advisories: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.all_levels:
            raise ValueError("all_levels must be a non-empty dict of LevelMetadata")
        if self.metadata.primary_level not in self.all_levels:
            raise ValueError(f"primary_level {self.metadata.primary_level!r} is absent from all_levels")
        self._validate_level_names()
        self._validate_export_stamps()
        self._validate_meter_rosters()

    def _validate_level_names(self) -> None:
        """Keep the embedded level labels consistent before publication or export."""
        for name, level in self.all_levels.items():
            _require_level_name(name, level.level_name)

    def _validate_export_stamps(self) -> None:
        """Check shallow-mutable, context-free policy declarations at in-memory boundaries.

        The loader independently checks *all* family stamps with its complete checked
        expression tables. Export and clone need not parse declarations again.
        """
        primary = self.metadata.primary_level
        pack_stamps: FamilyHashes = {}
        for family in scoped_families(False):
            if family.verify_on_export:
                field = family.hash_field(False)
                pack_stamps[field] = family.hash(self.family_values[family.key], HashContext({}, {}, primary, None), level=False)
        for name, level in self.all_levels.items():
            expected: FamilyHashes = {}
            for family in scoped_families(True):
                if not family.verify_on_export:
                    continue
                field = family.hash_field(True)
                digest = family.hash(level.family_values[family.key], HashContext({}, {}, name, None), level=True)
                expected[field] = digest
                if family.scope is Scope.PACK_REPLACEABLE_PER_LEVEL:
                    pack_field = family.hash_field(False)
                    if family.key not in level.replacements and digest != pack_stamps[pack_field]:
                        raise ValueError(f"Compiled universe level {name!r} inherited {family.key} disagrees with {pack_field}")
                    if name == primary:
                        pack_stamps[field] = digest
            _require_hashes(level.family_hashes, expected, prefix=f"all_levels.{name}.")
        _require_hashes(self.family_hashes, pack_stamps, prefix="")

    def exploration_policy_for_level(self, level_name: str) -> ResolvedExplorationPolicy:
        level = self.get_level(level_name)
        return resolve_exploration_policy(
            level.drive.intrinsic,
            behaviour=level.learner.behaviour,
            worlds=level.run.identity.worlds,
            max_episode_length=level.curriculum.curriculum.episode.time_limit,
        )

    def _validate_meter_rosters(self) -> None:
        """Keep authored bars, compiled declarations and public summaries aligned."""
        environment_names = tuple(meter.name for meter in self.environment.environment.meters)
        if any(not isinstance(name, str) or not name.strip() for name in environment_names) or len(set(environment_names)) != len(
            environment_names
        ):
            raise ValueError("Compiled universe environment meter roster must contain unique nonblank strings")
        for level_name, level in self.all_levels.items():
            names = tuple(meter.name for meter in level.bars.meters)
            if any(not isinstance(name, str) or not name.strip() for name in names) or len(set(names)) != len(names):
                raise ValueError(f"Compiled universe meter roster for {level_name!r} must contain unique nonblank strings")
            if tuple(meter.name for meter in level.meter_declarations) != names:
                raise ValueError(f"Compiled universe meter roster for {level_name!r} disagrees with meter declarations")
            if set(names) != set(environment_names):
                raise ValueError(f"Compiled universe meter roster for {level_name!r} disagrees with environment vocabulary")
            if tuple(meter.name for meter in level.meter_metadata.meters) != environment_names:
                raise ValueError(f"Compiled universe meter metadata for {level_name!r} disagrees with environment declaration order")
            if tuple(meter.index for meter in level.meter_metadata.meters) != tuple(range(len(environment_names))):
                raise ValueError(f"Compiled universe meter roster for {level_name!r} has inconsistent meter indices")

        selected = self.get_level(self.metadata.primary_level)
        metadata_names = tuple(meter.name for meter in selected.meter_metadata.meters)
        if (
            tuple(self.metadata.meter_names) != metadata_names
            or self.metadata.meter_count != len(metadata_names)
            or self.metadata.meter_name_to_index != {meter.name: meter.index for meter in selected.meter_metadata.meters}
        ):
            raise ValueError("Compiled universe selected meter roster disagrees with public metadata summary")

    @property
    def available_levels(self) -> list[str]:
        return sorted(self.all_levels.keys())

    def get_level(self, level_name: str) -> CompiledUniverse.LevelMetadata:
        if level_name not in self.all_levels:
            raise ValueError(f"Level '{level_name}' not found. Available: {list(self.all_levels.keys())}")
        return self.all_levels[level_name]

    def metadata_for_level(self, level_name: str) -> UniverseMetadata:
        """Return public metadata aligned to the requested level."""
        level = self.get_level(level_name)
        meter_names = tuple(meter.name for meter in level.meter_metadata.meters)
        meter_name_to_index = {meter.name: meter.index for meter in level.meter_metadata.meters}
        affordance_ids = tuple(affordance.id for affordance in level.affordance_metadata.affordances)
        affordance_id_to_index = {affordance.id: idx for idx, affordance in enumerate(level.affordance_metadata.affordances)}

        ticks_per_day = 0
        if self.stratum.stratum.temporal_support == "enabled" and level.curriculum.curriculum.active_temporal:
            day_length = level.curriculum.curriculum.day_length
            if day_length is None or day_length <= 0:
                raise ValueError(
                    "curriculum.day_length is required when temporal support is enabled and active_temporal=true. " f"Level: {level_name}"
                )
            ticks_per_day = day_length

        return replace(
            self.metadata,
            # primary_level MUST be re-projected with the rest. This method realigns
            # eight fields onto the requested level; leaving the ninth pointing at
            # the level the universe was COMPILED at makes the returned object
            # internally inconsistent, and primary_level is the one field that is
            # not recoverable from any other — L0_5_dual_resource and
            # L1_full_observability are identical on every hash a checkpoint stamps.
            primary_level=level_name,
            grid_cells=level.substrate.get_capacity(),
            meter_count=len(meter_names),
            meter_names=meter_names,
            meter_name_to_index=meter_name_to_index,
            affordance_count=len(affordance_ids),
            affordance_ids=affordance_ids,
            affordance_id_to_index=affordance_id_to_index,
            action_count=level.action_metadata.total_actions,
            observation_dim=level.token_spec.total_dims,
            ticks_per_day=ticks_per_day,
        )

    def clone(self) -> CompiledUniverse:
        """Clone the compiled universe."""
        return CompiledUniverse(
            metadata=deepcopy(self.metadata),
            family_values=deepcopy(self.family_values),
            family_hashes=dict(self.family_hashes),
            all_levels={name: _clone_level(level) for name, level in self.all_levels.items()},
            effect_expressions=deepcopy(self.effect_expressions),
            effect_commands=deepcopy(self.effect_commands),
            compiled_vfs_profiles=deepcopy(self.compiled_vfs_profiles) if self.compiled_vfs_profiles is not None else None,
            compiled_effect_catalog=deepcopy(self.compiled_effect_catalog) if self.compiled_effect_catalog is not None else None,
            vfs_history_spec=deepcopy(self.vfs_history_spec) if self.vfs_history_spec is not None else None,
            vfs_evaluation_marks=deepcopy(self.vfs_evaluation_marks) if self.vfs_evaluation_marks is not None else None,
            experiment_dir=self.experiment_dir,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to a serialization-friendly dictionary."""
        self._validate_level_names()
        self._validate_export_stamps()
        self._validate_meter_rosters()
        return {
            "compiled_schema_version": COMPILED_SCHEMA_VERSION,
            "metadata": _dataclass_to_plain(self.metadata),
            **encode_families(self.family_values, self.family_hashes, frozenset(), level=False),
            "authored_brain_hash": self.authored_brain_hash,
            "compiled_vfs_profiles": (
                _serialize_vfs_profiles(self.compiled_vfs_profiles) if self.compiled_vfs_profiles is not None else None
            ),
            "compiled_effect_catalog": (
                _serialize_effect_catalog(self.compiled_effect_catalog, self.effect_commands)
                if self.compiled_effect_catalog is not None
                else None
            ),
            "effect_expressions": {key: encode_expr(expr, root=self.experiment_dir) for key, expr in self.effect_expressions.items()},
            "vfs_evaluation_marks": (_serialize_evaluation_marks(self.vfs_evaluation_marks)),
            "experiment_dir": None if self.experiment_dir is None else str(self.experiment_dir),
            "all_levels": {
                name: {
                    "level_name": meta.level_name,
                    "level_expressions": {key: encode_expr(expr, root=self.experiment_dir) for key, expr in meta.level_expressions.items()},
                    "level_commands": {key: encode_commands(nodes) for key, nodes in meta.level_commands.items()},
                    "terminal_program": meta.terminal_program.to_plain(),
                    "legality_program": meta.legality_program.to_plain(),
                    "reward_program": meta.reward_program.to_plain(),
                    **encode_families(meta.family_values, meta.family_hashes, meta.replacements, level=True),
                    "token_spec": _serialize_token_spec(meta.token_spec),
                    "token_type_schema_hash": meta.token_type_schema_hash,
                    "layout_hash": meta.layout_hash,
                    "action_metadata": _serialize_action_metadata(meta.action_metadata),
                    "runtime_action_space": _dataclass_to_plain(meta.runtime_action_space),
                    "action_schema_hash": meta.action_schema_hash,
                    "transition_graph_hash": meta.transition_graph_hash,
                    "vfs_hash": meta.vfs_hash,
                    "meter_metadata": _dataclass_to_plain(meta.meter_metadata),
                    "meter_declarations": [_serialize_meter_declaration(meter) for meter in meta.meter_declarations],
                    "affordance_metadata": _dataclass_to_plain(meta.affordance_metadata),
                    "observation_schema_hash": meta.observation_schema_hash,
                    "vfs_variables": [var.model_dump(mode="json") for var in meta.vfs_variables],
                    "variable_schema_hash": meta.variable_schema_hash,
                    "token_advisories": list(meta.token_advisories),
                }
                for name, meta in self.all_levels.items()
            },
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CompiledUniverse:
        """Create CompiledUniverse from a dictionary produced by to_dict/save_to_cache."""
        from townlet.universe.compilers.actions import ActionCompiler
        from townlet.universe.compilers.artifact import (
            bind_stored_expressions,
            rebuild_profiles,
            recheck_declarations,
            require_product,
            validate_stored_commands,
        )
        from townlet.universe.compilers.effects import EffectsCompiler
        from townlet.universe.compilers.metadata import SCHEMA_VERSION, MetadataCompiler
        from townlet.universe.compilers.observation import ObservationCompiler
        from townlet.universe.compilers.vfs import VFSCompiler, compile_item_spawn_conditions
        from townlet.universe.errors import CompilationError, CompilationErrorCollector

        _validate_compiled_schema_version(payload, source="dictionary")
        known_fields = (*_UNIVERSE_PRODUCT_FIELDS, *artifact_family_fields(False))
        _refuse_unknown_fields(payload, known_fields, field_name="compiled universe")
        for field_name in known_fields:
            _required_field(payload, field_name)

        pack_values, stored_pack_hashes, _ = decode_families(payload, "compiled universe", level=False)
        stored_metadata = _required_mapping(payload, "metadata")
        primary_name = _required_field(stored_metadata, "metadata.primary_level")
        if not isinstance(primary_name, str):
            raise ValueError("Compiled universe cache field 'metadata.primary_level' must be a level name")
        experiment_dir = _experiment_dir(_required_field(payload, "experiment_dir"))
        raw_levels = _required_mapping(payload, "all_levels")
        level_families = {}
        for name in raw_levels:
            level_field = f"all_levels.{name}"
            meta = _required_mapping(raw_levels, level_field)
            level_fields = (*_LEVEL_PRODUCT_FIELDS, *artifact_family_fields(True))
            _refuse_unknown_fields(meta, level_fields, field_name=level_field)
            for field_name in level_fields:
                _required_field(meta, f"{level_field}.{field_name}")
            _require_level_name(name, meta["level_name"])
            level_families[name] = decode_families(meta, level_field, level=True)

        variables = pack_values["variables"]
        assert isinstance(variables, VariablesConfig)
        clock_errors = CompilationErrorCollector(stage="Compiled universe clock declaration")
        clocks = collect_clock_periods(
            variables,
            _required_mapping(payload, "variables")["declarations"],
            at=lambda pointer: Origin.synthetic(f"variables.{pointer}", pointer),
            errors=clock_errors,
        )
        try:
            clock_errors.check_and_raise()
        except CompilationError as exc:
            raise ValueError(str(exc)) from exc
        levels: dict[str, CurriculumLevel] = {}
        for name, (values, _, _) in level_families.items():
            authored = values["curriculum"]
            assert isinstance(authored, AuthoredCurriculumConfig)
            try:
                resolved = clocks.resolve(authored)
            except ValueError as exc:
                raise ValueError(f"Compiled universe cache field 'all_levels.{name}.curriculum': {exc}") from exc
            levels[name] = CurriculumLevel(name, values, resolved)
        declarations = RawConfigsV21(
            family_values=pack_values,
            levels=levels,
            experiment_dir=Path(".") if experiment_dir is None else experiment_dir,
            source_map=SourceMap(),
        )
        stratum = declarations.stratum.stratum
        substrates = {name: SubstrateFactory.build(stratum.substrate, level.arena) for name, level in levels.items()}
        checked = recheck_declarations(declarations, primary_name, substrates)
        compiled_vfs_profiles = rebuild_profiles(declarations, primary_name, checked.sites)
        expression_profiles = (compiled_vfs_profiles.global_profile, compiled_vfs_profiles.agent_profile)
        require_product(
            payload["compiled_vfs_profiles"], _serialize_vfs_profiles(compiled_vfs_profiles), field_name="compiled_vfs_profiles"
        )
        vfs_compiler = VFSCompiler()
        evaluation_marks = vfs_compiler.derive_evaluation_marks(declarations.variables)
        require_product(payload["vfs_evaluation_marks"], _serialize_evaluation_marks(evaluation_marks), field_name="vfs_evaluation_marks")
        history_spec = collect_history_requirements(*expression_profiles) or None
        effect_expressions = bind_stored_expressions(
            _required_mapping(payload, "effect_expressions"),
            {key: expr for key, expr in checked.sites.items() if key.startswith("effects:")},
            field_name="effect_expressions",
            root=experiment_dir,
        )
        sources = expression_sources(expression_profiles)
        items = declarations.items
        time_enabled = stratum.temporal_support == "enabled"
        effects_compiler = EffectsCompiler()
        effect_metadata = effects_compiler.effect_metadata(declarations.effects)
        effect_commands = {key: nodes for key, nodes in checked.commands.items() if key.startswith("effects:")}
        raw_effects = payload["compiled_effect_catalog"]
        if raw_effects is not None:
            stored_effects = _required_mapping(raw_effects, "compiled_effect_catalog.effects")
            _effect_budget_from_plain(
                _required_field(raw_effects, "compiled_effect_catalog.max_active_effects"), has_effects=bool(stored_effects)
            )
            if effect_metadata is not None and set(stored_effects) == set(effect_metadata.effects):
                if list(stored_effects) != list(effect_metadata.effects):
                    raise ValueError("Compiled universe cache field 'compiled_effect_catalog.effects' disagrees with declaration order")
        require_product(
            raw_effects,
            None if effect_metadata is None else _serialize_effect_catalog(effect_metadata, effect_commands),
            field_name="compiled_effect_catalog",
        )
        action_compiler = ActionCompiler()
        observation_compiler = ObservationCompiler()
        all_levels: dict[str, CompiledUniverse.LevelMetadata] = {}
        for name, (values, stored_hashes, replacements) in level_families.items():
            meta = raw_levels[name]
            level_field = f"all_levels.{name}"
            level = declarations.levels[name]
            substrate = substrates[name]
            level_action_metadata = action_compiler.build_action_space_metadata(
                substrate,
                declarations.actions,
                level.curriculum.curriculum.enabled_actions,
                level.affordances,
                items,
                declarations.action_label_overrides,
                level_name=name,
                source_map=None,
            )
            level_runtime_action_space = action_compiler.build_runtime_action_space(level_action_metadata)
            require_product(
                meta["action_metadata"], _serialize_action_metadata(level_action_metadata), field_name=f"{level_field}.action_metadata"
            )
            require_product(
                meta["runtime_action_space"],
                _dataclass_to_plain(level_runtime_action_space),
                field_name=f"{level_field}.runtime_action_space",
            )
            vfs_variables = vfs_compiler.build_runtime_variables(
                declarations.variables,
                meters=VFSCompiler.meters_in_index_order(declarations.environment, level.bars),
                affordances=[affordance.name for affordance in level.affordances.affordances],
                deployed=level.curriculum.curriculum.enabled_affordances,
            )
            serialized_variables = [var.model_dump(mode="json") for var in vfs_variables]
            require_product(meta["vfs_variables"], serialized_variables, field_name=f"{level_field}.vfs_variables")
            meter_declarations = observation_compiler.compile_meter_declarations(
                declarations.environment, level.bars, level_name=name, source_map=None
            )
            require_product(
                meta["meter_declarations"],
                [_serialize_meter_declaration(meter) for meter in meter_declarations],
                field_name=f"{level_field}.meter_declarations",
            )
            meter_metadata = MetadataCompiler.build_meter_metadata(declarations.environment, level.bars)
            affordance_metadata = MetadataCompiler.build_affordance_metadata(level.affordances)
            for field, summary in (("meter_metadata", meter_metadata), ("affordance_metadata", affordance_metadata)):
                require_product(meta[field], _dataclass_to_plain(summary), field_name=f"{level_field}.{field}")
            level_expressions = bind_stored_expressions(
                _required_mapping(meta, f"{level_field}.level_expressions"),
                checked.levels[name],
                field_name=f"{level_field}.level_expressions",
                root=experiment_dir,
            )
            level_commands = {
                key: decode_commands(nodes, field_name=f"{level_field}.level_commands.{key}")
                for key, nodes in _required_mapping(meta, f"{level_field}.level_commands").items()
            }
            validate_stored_commands(
                level_commands,
                {key: nodes for key, nodes in checked.commands.items() if key.startswith(("items:", f"levels/{name}/"))},
                field_name=f"{level_field}.level_commands",
            )
            level_schedule = lower_transition_schedule(
                runtime_action_space=level_runtime_action_space,
                level=level,
                level_name=name,
                vfs_variables=vfs_variables,
                expression_profiles=expression_profiles,
                checked=level_expressions,
            )
            terminal_program = lower_terminals(level, level_expressions)
            require_product(meta["terminal_program"], terminal_program.to_plain(), field_name=f"{level_field}.terminal_program")
            legality_program = lower_legality(level, level_runtime_action_space, level_expressions, source_map=None, substrate=substrate)
            require_product(meta["legality_program"], legality_program.to_plain(), field_name=f"{level_field}.legality_program")
            try:
                reward_program = lower_rewards(declarations, name, terminal_program, source_map=None)
            except CompilationError as exc:
                raise ValueError(f"Compiled universe cache field '{level_field}.reward_program' cannot be rebuilt: {exc}") from exc
            require_product(meta["reward_program"], reward_program.to_plain(), field_name=f"{level_field}.reward_program")
            appearance = level.items_appearance
            context = HashContext(checked.sites, checked.levels[name], name, level_schedule.transition_rule_program)
            hashes = level_hashes(values, context)
            for family in scoped_families(True):
                if family.scope is Scope.PACK_REPLACEABLE_PER_LEVEL and family.key not in replacements:
                    inherited = hashes.get(family.hash_field(True))
                    baseline = family.hash(pack_values[family.key], context, level=False)
                    if inherited != baseline:
                        raise ValueError(f"{level_field}: inherited {family.key} disagrees with {family.field(False)}")
            _require_hashes(stored_hashes, hashes, prefix=f"{level_field}.")
            stored_token_spec = _token_spec_from_plain(meta["token_spec"])
            try:
                token_spec, token_advisories = observation_compiler.build_token_spec(
                    substrate,
                    meter_declarations,
                    level.affordances,
                    items,
                    effect_metadata,
                    compiled_vfs_profiles,
                    vfs_variables,
                    declarations.brain_for_level(level),
                    enabled_affordances=level.curriculum.curriculum.enabled_affordances,
                    level_name=name,
                    source_map=None,
                    level_expressions=level_expressions,
                    effect_expressions=effect_expressions,
                    commands=checked.commands,
                )
            except CompilationError as exc:
                raise ValueError(f"Compiled universe cache field '{level_field}.token_spec' cannot be rebuilt: {exc}") from exc
            _verify_token_spec(name, stored_token_spec, token_spec)
            require_product(meta["token_spec"], _serialize_token_spec(token_spec), field_name=f"{level_field}.token_spec")
            require_product(meta["token_advisories"], list(token_advisories), field_name=f"{level_field}.token_advisories")
            all_levels[name] = CompiledUniverse.LevelMetadata(
                level_name=name,
                family_values=values,
                curriculum=level.curriculum,
                substrate=substrate,
                family_hashes=hashes,
                replacements=replacements,
                level_expressions=level_expressions,
                level_commands=level_commands,
                interactions=effects_compiler.lower_interactions(
                    name,
                    level.affordances.affordances,
                    items,
                    effects_compiler.build_symbols(
                        variables=vfs_variables,
                        meter_names=(meter.name for meter in level.bars.meters),
                        compiled_vfs_profiles=compiled_vfs_profiles,
                        expressions=sources,
                        time_enabled=time_enabled,
                    ),
                    source_map=None,
                    checked=level_expressions,
                    commands=level_commands,
                ),
                terminal_program=terminal_program,
                legality_program=legality_program,
                reward_program=reward_program,
                spawn_program=(
                    None
                    if appearance is None
                    else compile_item_spawn_conditions(
                        appearance, checked=level_expressions, expressions=sources, source_map=None, level_name=name
                    )
                ),
                token_spec=token_spec,
                token_type_schema_hash=_required_field(meta, f"all_levels.{name}.token_type_schema_hash"),
                layout_hash=_required_field(meta, f"all_levels.{name}.layout_hash"),
                action_metadata=level_action_metadata,
                runtime_action_space=level_runtime_action_space,
                action_schema_hash=_required_field(meta, f"all_levels.{name}.action_schema_hash"),
                transition_graph_hash=_required_field(meta, f"all_levels.{name}.transition_graph_hash"),
                transition_schedule=level_schedule,
                vfs_hash=_required_field(meta, f"all_levels.{name}.vfs_hash"),
                meter_metadata=meter_metadata,
                meter_declarations=meter_declarations,
                affordance_metadata=affordance_metadata,
                observation_schema_hash=_required_field(meta, f"all_levels.{name}.observation_schema_hash"),
                vfs_variables=vfs_variables,
                variable_schema_hash=_required_field(meta, f"all_levels.{name}.variable_schema_hash"),
                token_advisories=tuple(_required_field(meta, f"all_levels.{name}.token_advisories")),
            )

        primary = all_levels[primary_name]
        universe_summary = MetadataCompiler.derive_universe_summary(declarations, primary, experiment_dir=declarations.experiment_dir)
        universe_summary["schema_version"] = SCHEMA_VERSION
        for field, value in universe_summary.items():
            field_name = f"metadata.{field}"
            stored = _required_field(stored_metadata, field_name)
            try:
                require_product(stored, _dataclass_to_plain(value), field_name=field_name)
            except ValueError as exc:
                if field == "grid_cells" and primary.arena is not None:
                    raise ValueError(f"{exc}. Expected capacity {value} comes from 'all_levels.{primary_name}.arena'") from exc
                raise
        metadata = UniverseMetadata(**{**stored_metadata, **universe_summary})
        computed_pack_hashes = pack_hashes(
            pack_values,
            primary.family_hashes,
            HashContext(checked.sites, checked.levels[primary_name], primary_name, None),
        )
        _require_hashes(stored_pack_hashes, computed_pack_hashes, prefix="")
        compiled = CompiledUniverse(
            metadata=metadata,
            family_values=pack_values,
            family_hashes=computed_pack_hashes,
            compiled_vfs_profiles=compiled_vfs_profiles,
            compiled_effect_catalog=effect_metadata,
            effect_expressions=effect_expressions,
            effect_commands=effect_commands,
            vfs_history_spec=history_spec,
            vfs_evaluation_marks=evaluation_marks,
            experiment_dir=experiment_dir,
            all_levels=all_levels,
        )
        _validate_compiled_product_hashes(compiled)
        # Validate transport types before comparing with the independently resolved run.
        if _required_field(payload, "authored_brain_hash") != compiled.authored_brain_hash:
            raise ValueError("authored_brain_hash disagrees with the selected brain")
        return replace(
            compiled,
            compiled_effect_catalog=effects_compiler.lower_catalog(
                effect_metadata,
                effects_compiler.build_symbols(
                    variables=primary.vfs_variables,
                    meter_names=(meter.name for meter in primary.bars.meters),
                    compiled_vfs_profiles=compiled_vfs_profiles,
                    expressions=sources,
                    time_enabled=time_enabled,
                ),
                effect_expressions,
                effect_commands,
            ),
        )

    def save_to_cache(self, path: Path) -> None:
        """Serialize compiled universe to MessagePack file."""
        data = self.to_dict()
        packed = msgpack.packb(data, use_bin_type=True)
        # Publish only after a complete write and close on the destination filesystem.
        with TemporaryDirectory(dir=path.parent, prefix=".universe-") as directory:
            staged = Path(directory) / path.name
            staged.write_bytes(packed)
            try:
                mode = path.stat().st_mode
            except FileNotFoundError:
                pass
            else:
                staged.chmod(S_IMODE(mode))
            staged.replace(path)

    @classmethod
    def load_from_cache(cls, path: Path) -> CompiledUniverse:
        """Deserialize a compiled universe from MessagePack file."""
        payload = msgpack.unpackb(path.read_bytes(), raw=False, strict_map_key=False, object_pairs_hook=_unique_artifact_mapping)
        _validate_compiled_schema_version(payload, source=str(path))
        return cls.from_dict(payload)

    # Runtime adapters -----------------------------------------------------

    def to_level(self, level_name: str) -> CompiledUniverse.LevelMetadata:
        """Return per-level metadata (raises if missing)."""
        return self.get_level(level_name)

    # === Runtime adapters ===

    def create_environment(
        self,
        *,
        num_agents: int,
        level_name: str,
        device: str | torch.device,
        world_roster: WorldRosterDeclaration,
        training_seed: int,
        lane_world_ids: tuple[str, ...],
    ):
        """Instantiate a VectorizedHamletEnv from this compiled universe.

        Args:
            num_agents: Number of parallel agents to simulate.
            level_name: Curriculum level name to instantiate. Must be provided
                explicitly; no default level selection is performed.
            device: PyTorch device or device string (e.g., \"cpu\", \"cuda\"). Required.
            world_roster: Explicit authored world declaration.
            training_seed: Explicit nonnegative run seed.
            lane_world_ids: Exact declared world membership in requested lane order.

        Returns:
            VectorizedHamletEnv instance
        """

        # Lazy import to avoid circular dependency at module import time.
        from townlet.environment.vectorized_env import VectorizedHamletEnv

        return VectorizedHamletEnv.from_universe(
            self,
            level_name=level_name,
            num_agents=num_agents,
            device=device,
            world_roster=world_roster,
            training_seed=training_seed,
            lane_world_ids=lane_world_ids,
        )


def _clone_level(level: CompiledUniverse.LevelMetadata) -> CompiledUniverse.LevelMetadata:
    """Deep-copy one level; the two action products go through their own plain round trip.

    `ActionInfo` and `RuntimeAction` hold `costs` as a read-only mappingproxy, which
    `copy.deepcopy` cannot pickle. The artifact serializers already know how to take
    them apart and rebuild them, so a clone uses that path instead of sharing them.
    """
    return replace(
        level,
        **{
            field.name: deepcopy(getattr(level, field.name))
            for field in fields(level)
            if field.name not in {"action_metadata", "runtime_action_space"}
        },
        action_metadata=_action_space_metadata_from_plain(_dataclass_to_plain(level.action_metadata)),
        runtime_action_space=_runtime_action_space_from_plain(_dataclass_to_plain(level.runtime_action_space)),
    )


def _dataclass_to_plain(obj: Any) -> Any:
    if is_dataclass(obj):
        return {f.name: _dataclass_to_plain(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Mapping):
        return {key: _dataclass_to_plain(value) for key, value in obj.items()}
    if isinstance(obj, list | tuple):
        return [_dataclass_to_plain(value) for value in obj]
    if isinstance(obj, slice):
        return [obj.start, obj.stop]
    return obj


def _serialize_evaluation_marks(marks: dict[str, set[str]] | None) -> dict[str, list[str]] | None:
    return None if marks is None else {key: sorted(names) for key, names in marks.items()}


def _missing_required_field(field_name: str) -> ValueError:
    return ValueError(f"Compiled universe cache is missing required field '{field_name}'; recompile the config pack.")


def _unique_artifact_mapping(pairs: list[tuple[Any, Any]]) -> dict[Any, Any]:
    result: dict[Any, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Compiled universe cache has duplicate field {key!r}")
        result[key] = value
    return result


def _required_field(payload: Mapping[str, Any], field_name: str) -> Any:
    key = field_name.rsplit(".", 1)[-1]
    if key not in payload:
        raise _missing_required_field(field_name)
    return payload[key]


def _required_mapping(payload: Mapping[str, Any], field_name: str) -> Mapping[str, Any]:
    value = _required_field(payload, field_name)
    if not isinstance(value, Mapping):
        raise ValueError(f"Compiled universe cache field '{field_name}' must be a mapping; recompile the config pack.")
    return value


def _validate_compiled_schema_version(payload: Mapping[str, Any], *, source: str) -> None:
    schema_version = _required_field(payload, "compiled_schema_version")
    if schema_version != COMPILED_SCHEMA_VERSION:
        raise ValueError(
            f"Compiled universe schema mismatch for {source}: "
            f"found '{schema_version}', expected '{COMPILED_SCHEMA_VERSION}'. "
            "Recompile the config pack with `python -m townlet.universe compile <config_dir>`."
        )


def _refuse_unknown_fields(payload: Mapping[str, Any], known: tuple[str, ...], *, field_name: str) -> None:
    """A key this schema version never writes marks a stale or foreign artifact; it fails loudly, never silently."""
    unknown = sorted(set(payload) - set(known))
    if unknown:
        raise ValueError(
            f"Compiled universe cache field '{field_name}' carries unknown field(s) {unknown!r} for schema "
            f"{COMPILED_SCHEMA_VERSION}; the artifact is stale or foreign. Recompile the config pack."
        )


def _require_exact_keys(payload: Mapping[str, Any], expected: set[str], *, field_name: str) -> None:
    actual = set(payload)
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        raise ValueError(
            f"Compiled universe cache field '{field_name}' must carry exactly {sorted(expected)!r}; "
            f"missing {missing!r}, unknown {unknown!r}. Recompile the config pack."
        )


def _experiment_dir(raw: str | None) -> Path | None:
    if raw is None:
        return None
    return Path(raw)


def _require_hashes(stored: FamilyHashes, computed: FamilyHashes, *, prefix: str) -> None:
    for key, value in computed.items():
        if stored[key] != value:
            raise ValueError(f"Compiled universe cache field '{prefix}{key}' disagrees with its checked declaration")


def _require_level_name(name: str, embedded_name: object) -> None:
    if embedded_name != name:
        raise ValueError(f"Compiled universe level_name disagrees with all_levels key {name!r}: {embedded_name!r}")


def _verify_token_spec(level_name: str, stored: TokenSpec, rebuilt: TokenSpec) -> None:
    if stored.position_rank != rebuilt.position_rank:
        raise _token_coherence_error(
            level_name, f"TokenSpec position_rank {stored.position_rank} does not match substrate rank {rebuilt.position_rank}"
        )
    roster = tuple(row.type_name for row in stored.types)
    if roster != TOKEN_TYPE_ROSTER:
        raise _token_coherence_error(level_name, f"TokenSpec types {roster!r} do not match the exact engine roster {TOKEN_TYPE_ROSTER!r}")
    for actual, expected in zip(stored.types, rebuilt.types, strict=True):
        if actual.slot_bindings != expected.slot_bindings:
            raise _token_coherence_error(level_name, f"{actual.type_name} slot bindings disagree with rebuilt token_spec")
        if actual.slot_context_payloads != expected.slot_context_payloads:
            raise _token_coherence_error(level_name, f"{actual.type_name} slot context payloads disagree with rebuilt token_spec")
        if actual.effect_catalog_contexts != expected.effect_catalog_contexts:
            raise _token_coherence_error(level_name, f"{actual.type_name} effect catalog contexts disagree with rebuilt token_spec")


def _validate_compiled_product_hashes(compiled: CompiledUniverse) -> None:
    selected = compiled.get_level(compiled.metadata.primary_level)
    profiles = compiled.compiled_vfs_profiles
    assert profiles is not None and profiles.item_profiles is not None
    variable_hash = compute_variable_schema_hash(selected.vfs_variables, profiles.item_profiles)
    expression_hash = compute_expression_schema_hash(global_profile=profiles.global_profile, agent_profile=profiles.agent_profile)
    for level_name, level in compiled.all_levels.items():
        if level.substrate.position_dim != compiled.metadata.position_dim:
            raise _token_coherence_error(
                level_name,
                f"arena substrate position rank {level.substrate.position_dim} does not match universe position rank "
                f"{compiled.metadata.position_dim}",
            )
        computed_hashes = {
            "action_schema_hash": compute_action_schema_hash(level.runtime_action_space.actions, level.level_expressions),
            "transition_graph_hash": identity(level.transition_schedule),
            "variable_schema_hash": variable_hash,
            "token_type_schema_hash": compute_token_type_schema_hash(level.token_spec),
            "layout_hash": compute_token_layout_hash(level.token_spec),
            "observation_schema_hash": compute_observation_schema_hash(level.token_spec),
        }
        computed_hashes["vfs_hash"] = compute_vfs_hash(
            computed_hashes["variable_schema_hash"],
            computed_hashes["observation_schema_hash"],
            computed_hashes["action_schema_hash"],
            computed_hashes["transition_graph_hash"],
            expression_hash,
        )
        for field_name, computed_value in computed_hashes.items():
            stored_value = getattr(level, field_name)
            if stored_value != computed_value:
                raise _token_coherence_error(
                    level_name,
                    f"stored {field_name} {stored_value!r} does not match recomputed value {computed_value!r}",
                )


def _token_coherence_error(level_name: str, detail: str) -> ValueError:
    return ValueError(f"Compiled universe cache token coherence failure for level {level_name!r}: {detail}; recompile the config pack.")


def _serialize_action_metadata(metadata: ActionSpaceMetadata) -> dict[str, Any]:
    # String keys have the same wire representation in JSON and MessagePack.
    return {
        **_dataclass_to_plain(metadata),
        "labels": {str(key): value for key, value in metadata.labels.items()},
    }


def _action_space_metadata_from_plain(payload: Mapping[str, Any], field_name: str = "action_space_metadata") -> ActionSpaceMetadata:
    return ActionSpaceMetadata(
        total_actions=_required_field(payload, f"{field_name}.total_actions"),
        actions=tuple(ActionMetadata(**entry) for entry in _required_field(payload, f"{field_name}.actions")),
        labels=_required_field(payload, f"{field_name}.labels"),
        label_description=_required_field(payload, f"{field_name}.label_description"),
        label_domain=_required_field(payload, f"{field_name}.label_domain"),
    )


def _runtime_action_space_from_plain(payload: Mapping[str, Any], field_name: str = "runtime_action_space") -> RuntimeActionSpace:
    return RuntimeActionSpace(
        actions=tuple(RuntimeAction(**entry) for entry in _required_field(payload, f"{field_name}.actions")),
        substrate_action_count=_required_field(payload, f"{field_name}.substrate_action_count"),
        custom_action_count=_required_field(payload, f"{field_name}.custom_action_count"),
        affordance_action_count=_required_field(payload, f"{field_name}.affordance_action_count"),
        enabled_action_names=_required_field(payload, f"{field_name}.enabled_action_names"),
    )


def _serialize_meter_declaration(meter: MeterDeclaration) -> dict[str, Any]:
    """Serialize the compiler-owned declaration consumed by the live meter publisher."""
    return {
        "name": meter.name,
        "normalization": meter.normalization.model_dump(mode="json"),
        "initial": meter.initial,
        "min": meter.min,
        "max": meter.max,
        "lethal_min": meter.lethal_min,
        "lethal_max": meter.lethal_max,
        "passive_depletion": meter.passive_depletion,
        "move_depletion": meter.move_depletion,
        "interact_depletion": meter.interact_depletion,
        "natural_recovery": meter.natural_recovery,
    }


def _serialize_token_spec(spec: TokenSpec) -> dict[str, Any]:
    """Serialize a TokenSpec to a msgpack-safe dict.

    `payload_features` are serialized even though they are engine constants: the artifact
    is self-describing (token-obs spec §2), and `TokenTypeSchema.__post_init__` compares
    them against the running engine's schema on load — a cache whose payload schema
    disagrees with the engine refuses loudly instead of deserializing a lie.
    """
    return {
        "encoding_version": spec.encoding_version,
        "transport_version": spec.transport_version,
        "position_rank": spec.position_rank,
        "types": [
            {
                "type_name": t.type_name,
                "payload_features": list(t.payload_features),
                "capacity": t.capacity,
                "slot_bindings": [
                    {
                        "slot_index": binding.slot_index,
                        "filler_kind": binding.filler_kind,
                        "filler_ref": binding.filler_ref,
                        "scope": None if binding.scope is None else str(binding.scope),
                    }
                    for binding in t.slot_bindings
                ],
                "slot_context_payloads": [list(context) for context in t.slot_context_payloads],
                "effect_catalog_contexts": [
                    {"context_ref": context.context_ref, "fixed_payload": list(context.fixed_payload)}
                    for context in t.effect_catalog_contexts
                ],
            }
            for t in spec.types
        ],
    }


def _token_spec_from_plain(payload: Mapping[str, Any] | None) -> TokenSpec:
    if payload is None:
        raise ValueError(
            "Compiled universe cache carries a null `token_spec`. The TokenSpec IS the artifact's "
            "observation product since COMPILED_SCHEMA_VERSION 1.22; recompile the config pack."
        )
    if not isinstance(payload, Mapping):
        raise ValueError("Compiled universe cache field 'token_spec' must be a mapping; recompile the config pack.")
    _require_exact_keys(
        payload,
        {"encoding_version", "transport_version", "position_rank", "types"},
        field_name="token_spec",
    )
    position_rank = payload["position_rank"]
    if isinstance(position_rank, bool) or not isinstance(position_rank, int):
        raise ValueError(f"Compiled universe cache token_spec.position_rank must be an integer, got {position_rank!r}")
    if not 0 <= position_rank <= MAX_POSITION_RANK:
        raise ValueError(f"Compiled universe cache token_spec.position_rank must be within [0, {MAX_POSITION_RANK}], got {position_rank}")
    transport_version = payload["transport_version"]
    if transport_version != TOKEN_TRANSPORT_VERSION:
        raise ValueError(
            f"Compiled universe cache token_spec.transport_version must be {TOKEN_TRANSPORT_VERSION!r}, "
            f"got {transport_version!r}; recompile the config pack."
        )
    raw_types = payload["types"]
    if not isinstance(raw_types, list | tuple):
        raise ValueError("Compiled universe cache token_spec.types must be a sequence; recompile the config pack.")
    types: list[TokenTypeSchema] = []
    for type_index, raw_entry in enumerate(raw_types):
        type_field = f"token_spec.types[{type_index}]"
        if not isinstance(raw_entry, Mapping):
            raise ValueError(f"Compiled universe cache field '{type_field}' must be a mapping; recompile the config pack.")
        _require_exact_keys(
            raw_entry,
            {
                "type_name",
                "payload_features",
                "capacity",
                "slot_bindings",
                "slot_context_payloads",
                "effect_catalog_contexts",
            },
            field_name=type_field,
        )
        raw_bindings = raw_entry["slot_bindings"]
        if not isinstance(raw_bindings, list | tuple):
            raise ValueError(f"Compiled universe cache field '{type_field}.slot_bindings' must be a sequence")
        bindings: list[SlotBinding] = []
        for binding_index, raw_binding in enumerate(raw_bindings):
            binding_field = f"{type_field}.slot_bindings[{binding_index}]"
            if not isinstance(raw_binding, Mapping):
                raise ValueError(f"Compiled universe cache field '{binding_field}' must be a mapping")
            _require_exact_keys(raw_binding, {"slot_index", "filler_kind", "filler_ref", "scope"}, field_name=binding_field)
            bindings.append(
                SlotBinding(
                    slot_index=raw_binding["slot_index"],
                    filler_kind=raw_binding["filler_kind"],
                    filler_ref=raw_binding["filler_ref"],
                    scope=raw_binding["scope"],
                )
            )

        raw_slot_contexts = raw_entry["slot_context_payloads"]
        if not isinstance(raw_slot_contexts, list | tuple):
            raise ValueError(f"Compiled universe cache field '{type_field}.slot_context_payloads' must be a sequence")
        slot_contexts: list[tuple[float, ...]] = []
        for context_index, raw_context in enumerate(raw_slot_contexts):
            if not isinstance(raw_context, list | tuple):
                raise ValueError(f"Compiled universe cache field '{type_field}.slot_context_payloads[{context_index}]' must be a sequence")
            slot_contexts.append(tuple(raw_context))

        raw_effect_contexts = raw_entry["effect_catalog_contexts"]
        if not isinstance(raw_effect_contexts, list | tuple):
            raise ValueError(f"Compiled universe cache field '{type_field}.effect_catalog_contexts' must be a sequence")
        effect_contexts: list[TokenContext] = []
        for context_index, raw_context in enumerate(raw_effect_contexts):
            context_field = f"{type_field}.effect_catalog_contexts[{context_index}]"
            if not isinstance(raw_context, Mapping):
                raise ValueError(f"Compiled universe cache field '{context_field}' must be a mapping")
            _require_exact_keys(raw_context, {"context_ref", "fixed_payload"}, field_name=context_field)
            fixed_payload = raw_context["fixed_payload"]
            if not isinstance(fixed_payload, list | tuple):
                raise ValueError(f"Compiled universe cache field '{context_field}.fixed_payload' must be a sequence")
            effect_contexts.append(TokenContext(context_ref=raw_context["context_ref"], fixed_payload=tuple(fixed_payload)))

        payload_features = raw_entry["payload_features"]
        if not isinstance(payload_features, list | tuple):
            raise ValueError(f"Compiled universe cache field '{type_field}.payload_features' must be a sequence")
        types.append(
            TokenTypeSchema(
                type_name=raw_entry["type_name"],
                payload_features=tuple(payload_features),
                capacity=raw_entry["capacity"],
                slot_bindings=tuple(bindings),
                slot_context_payloads=tuple(slot_contexts),
                effect_catalog_contexts=tuple(effect_contexts),
            )
        )
    return TokenSpec(
        types=tuple(types),
        position_rank=position_rank,
        transport_version=transport_version,
        encoding_version=payload["encoding_version"],
    )


def _serialize_compiled_variable(var: Any) -> dict[str, Any]:
    """Serialize one CompiledVariable with its checked expression AST."""
    return {
        "name": var.name,
        "type": var.type,
        "expression": var.expression,
        "ast": None if var.ast is None else encode_ast(var.ast),
        "initial_value": var.initial_value,
        "result_type": var.result_type,
        "exposed_to": list(var.exposed_to),
        "lifetime": var.lifetime,
        "readable_by": list(var.readable_by),
        "writable_by": list(var.writable_by),
        "shape": var.shape,
        "initial_value_mode": var.initial_value_mode,
        "initial_value_params": var.initial_value_params,
        "dims": var.dims,
        "semantic_type": var.semantic_type,
        "normalization": None if var.normalization is None else var.normalization.model_dump(mode="json", exclude_none=True),
    }


def _serialize_profile(profile: Any) -> dict[str, Any] | None:
    """Serialize a CompiledGlobalProfile (used for both global and agent profiles)."""
    if profile is None:
        return None
    return {
        "variables": [_serialize_compiled_variable(var) for var in profile.variables],
        "dependencies": {name: list(deps) for name, deps in profile.dependencies.items()},
    }


def _serialize_vfs_profiles(profiles: CompiledVFSProfiles) -> dict[str, Any]:
    """Serialize CompiledVFSProfiles to dict."""

    result: dict[str, Any] = {
        "global_profile": _serialize_profile(profiles.global_profile),
        "agent_profile": _serialize_profile(profiles.agent_profile),
    }

    if profiles.item_profiles:
        item_profiles_serialized: dict[str, Any] = {}
        for name, profile in profiles.item_profiles.items():
            item_profiles_serialized[name] = {
                "profile_name": profile.profile_name,
                "variables": [_serialize_compiled_variable(var) for var in profile.variables],
            }
        result["item_profiles"] = item_profiles_serialized
    else:
        result["item_profiles"] = None

    return {key: _dataclass_to_plain(value) for key, value in result.items()}


def _serialize_effect_catalog(catalog: EffectCatalog, commands: Mapping[str, tuple[CommandNode, ...]]) -> dict[str, Any]:
    """Transport effect metadata and resolved syntax, never its lifecycle programs."""
    from townlet.universe.compilers.effects import EFFECT_HOOKS, effect_key

    return {
        "max_active_effects": None if catalog.max_active_effects is None else dict(catalog.max_active_effects),
        "effects": {
            effect_id: {
                "id": effect.id,
                "scope": effect.scope,
                "duration": effect.duration,
                "reapply_policy": effect.reapply_policy,
                "observable": effect.observable,
                **{hook: encode_commands(commands[effect_key(position, hook)]) for hook in EFFECT_HOOKS},
            }
            for position, (effect_id, effect) in enumerate(catalog.effects.items())
        },
    }


def _effect_budget_from_plain(payload: Any, *, has_effects: bool) -> dict[str, int] | None:
    field_name = "compiled_effect_catalog.max_active_effects"
    if payload is None:
        if has_effects:
            raise ValueError(
                f"Compiled universe cache field '{field_name}' must be a mapping when effects are present; " "recompile the config pack."
            )
        return None
    if not isinstance(payload, Mapping):
        raise ValueError(f"Compiled universe cache field '{field_name}' must be a mapping; recompile the config pack.")
    if not has_effects:
        raise ValueError(
            f"Compiled universe cache field '{field_name}' must be null when no effects are present; recompile the config pack."
        )

    expected_scopes = set(EFFECT_SCOPE_VOCABULARY)
    missing = [scope for scope in EFFECT_SCOPE_VOCABULARY if scope not in payload]
    unknown = [key for key in payload if key not in expected_scopes]
    if missing or unknown:
        raise ValueError(
            f"Compiled universe cache field '{field_name}' must contain exactly {EFFECT_SCOPE_VOCABULARY}; "
            f"missing {missing}, unknown {unknown}; recompile the config pack."
        )

    budget: dict[str, int] = {}
    for scope in EFFECT_SCOPE_VOCABULARY:
        value = payload[scope]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(
                f"Compiled universe cache field '{field_name}.{scope}' must be a non-negative integer, got {value!r}; "
                "recompile the config pack."
            )
        budget[scope] = value
    return budget
