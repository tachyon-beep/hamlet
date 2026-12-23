"""Immutable CompiledUniverse artifact with multi-level support."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass, replace
from math import isfinite
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory
from typing import Any

import msgpack  # type: ignore[import]
from pydantic import BaseModel

from townlet.config.actions_config import ActionsConfig
from townlet.config.affordances_config import AffordancesConfig
from townlet.config.brain_config import BrainConfig
from townlet.config.drive_config import DriveConfig
from townlet.config.effects_config import EFFECT_SEMANTICS_VERSION
from townlet.config.evaluation_config import EvaluationConfig, EvaluationWorlds
from townlet.config.experiment_config import ExperimentConfig
from townlet.config.exploration_policy import ResolvedExplorationPolicy, resolve_exploration_policy
from townlet.config.items_config import SPAWN_SEMANTICS_VERSION, ItemsAppearanceConfig, ItemsCatalogConfig
from townlet.config.learner_config import LearnerConfig
from townlet.config.level_config import AuthoredLevelConfig, ClockReference, LevelConfig
from townlet.config.measures_config import MeasureConfig
from townlet.config.presentation_config import PresentationConfig
from townlet.config.rules_config import RulesConfig, effective_rule_sources
from townlet.config.run_config import RunConfig, RunIdentityConfig
from townlet.config.stratum_config import StratumConfig
from townlet.config.variables_config import VariablesConfig
from townlet.curriculum.practice_program import CandidateProgram, PracticeProgram
from townlet.effects.catalog import EffectCatalog
from townlet.effects.limits import ExecutionLimits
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
from townlet.universe.compilers.movement import compile_movement
from townlet.universe.compilers.practice import lower_candidate, lower_practice
from townlet.universe.compilers.rewards import CompiledRewards, lower_rewards
from townlet.universe.compilers.terminals import CompiledTerminals, lower_terminals
from townlet.universe.dto import (
    ActionMetadata,
    ActionSpaceMetadata,
    AffordanceMetadata,
    LevelSummary,
    RuntimeAction,
    RuntimeActionSpace,
    UniverseMetadata,
)
from townlet.universe.dto.group_table import GroupTable, derive_group_table
from townlet.universe.dto.token_spec import (
    EFFECT_SCOPE_VOCABULARY,
    TOKEN_TRANSPORT_VERSION,
    TOKEN_TYPE_ROSTER,
    BindingDegradation,
    IdentityKey,
    SlotBinding,
    TokenContext,
    TokenSpec,
    TokenTypeSchema,
    TypeTraits,
    identity_keys,
)
from townlet.universe.families import (
    AUTHORED_LEVEL,
    LEVEL_ARENA,
    LEVEL_CANDIDATE,
    LEVEL_MEASURES,
    LEVEL_MOVEMENT,
    LEVEL_PRACTICE,
    PACK_EFFECTS,
    PACK_GROUPS,
    WORLD_VARIABLES,
    FamilyHash,
    FamilyHashes,
    FamilyValues,
    HashContext,
    OptionalConfig,
    RequiredConfig,
    Role,
    Scope,
    artifact_family_fields,
    bind_progress_measure,
    checkpoint_fields,
    decode_families,
    encode_families,
    level_hashes,
    lowered_items,
    lowered_variables,
    measure_as_written,
    pack_hashes,
    resume_gate_hash,
    scoped_families,
)
from townlet.universe.parsed_pack import ParsedLevel, ParsedPack
from townlet.universe.source_map import SourceMap
from townlet.universe.token_hashes import (
    compute_observation_schema_hash,
    compute_token_layout_hash,
    compute_token_type_schema_hash,
)
from townlet.vfs.history import collect_history_requirements
from townlet.vfs.namespace import expression_sources
from townlet.vfs.profiles import CompiledGlobalProfile, CompiledItemProfile
from townlet.vfs.schema import VariableDef
from townlet.vfs.schema_hashes import (
    EXPRESSION_SEMANTICS_VERSION,
    compute_action_schema_hash,
    compute_expression_schema_hash,
    compute_variable_schema_hash,
    compute_vfs_hash,
)
from townlet.vfs.transition_schedule import (
    VTCTransitionSchedule,
    lower_transition_schedule,
    write_order_refusals,
)
from townlet.vfs.vtc import VTCWriteRefusalError
from townlet.world.expression.checked import Expr, Origin

# 1.17: every compiled `ObservationField` carries a required `feature` (and `feature_ref` for
# meters) from `townlet.universe.dto.observation_feature`; the runtime dispatches on it instead
# of on field names. No pack changes for this cut, so no config fingerprint moves;
# a pre-cut cache would deserialize into a DTO that now requires `feature` and fail obscurely —
# the bump makes it the "recompile" error instead.
# 1.20: UniverseMetadata dropped the never-computed economics fields
# (max_sustainable_income, total_affordance_costs, economic_balance — hardcoded 0.0 since
# introduction). A 1.19 cache's metadata payload carries the extra keys and would fail
# UniverseMetadata(**payload) obscurely; the bump makes it the "recompile" error instead.
# 1.21: the artifact gains the `token_spec` block with its two hashes —
# `token_type_schema_hash` (transfer contract) and `layout_hash` (flat-net contract) — and
# `token_advisories`, ALONGSIDE the unchanged observation_spec family (swapped in 1.22).
# The new fields are required in the payload, so a 1.20 cache would fail from_dict on a
# missing-field error naming one key; the bump makes it the "recompile" error instead.
# 1.22: THE CUT. The `observation_spec`, `observation_activity`,
# `vfs_observation_fields`, `vfs_observation_spec` and `effect_observation_slots` blocks are
# DELETED and the `token_spec` block is the artifact's only observation product;
# `observation_schema_hash` is REDEFINED over the TokenSpec and therefore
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
# `exposed_to` and the complete normalization (before, expression text and
# semantic_type entered no checkpoint-gated hash). The artifact also carries the required
# pack-scope `variables_hash`, the canonical content of the discovered `variables`
# declaration. The cache key does not move for an unchanged pack, so a 1.34 artifact
# would serve the old `vfs_hash` and lack the new field; refuse it as stale.
# 1.36: the pair/message/agent_private scopes, the `extents` block, `message_token` and
# `UniverseMetadata.num_message_slots` are deleted. The variable_element scope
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
# 1.39: one spelling per reference. `effects_schema` and the dead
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
# 1.85 stores meters as bounded variables: every variable carries its bounds, meter metadata
# names variable ids, and the agent state roster is the stored agent scalars in declaration order.
# 1.86 has no bars family, meter declarations or meter metadata: token encoding token-2.0
# publishes every exposed variable as a variable_element and each blocked cell as structure.
# 1.87 stores each presentation meter's critical_below and critical_above, and admits a null color.
# 1.88 stores each level's binding_degradations (what its brain reads but cannot bind), recomputed
# and compared on load like the token advisories.
# 1.89 stores each level's identity_keys (the declared thing each token stands for), recomputed and
# compared on load.
# 1.90 stores the `traits` mapping of the variables, effects and affordances declarations.
# 1.91 stores each level's token traits (the traits each published token carries, per type).
# 1.92 adds the agent reductions: the global-expression and transition-rule read contexts carry the
# agent-roster requirement, which a stored read context records.
# 1.93 drops the primary level: one content-addressed artifact per pack. `metadata` keeps only
# pack-scope facts and provenance (a level's shape is `level_summary(name)`, never serialized),
# and the pack-scope brain stamps `brain_hash` and `authored_brain_hash` are gone.
# 1.94 is shared by the 0.2.1 schema migration. Level settings replace curriculum
# declarations, Q heads declare their hidden stack, and region and item tokens change.
# 1.95 stores the group table and uses catalog_contexts for every selector.
# 1.96 binds named object programs, collection member paths, slots and owner contexts.
# 1.97 preserves source and ordering evidence and binds the corrected VFS
# read timing and independent command draws. Rebuild older plans from source.
# 1.98 binds world interaction layouts, event order, reward delivery and checked measurement expressions.
# 1.99 binds independent command branches, bounded delivery and source-row transition reads.
# 1.100 stores the declared execution limits in the effects declaration. An older artifact
# ran under engine constants, so rebuild it from a pack that declares them.
# 1.101 types an effect hook's elapsed and remaining ticks as int. An older hook was checked against floats.
# It also binds the spawn attempt rules into items_appearance_hash.
# 1.102 stores each level's practice plan and candidate rule with their checked expressions and compiled
# programs. Every level now carries a practice_hash, null without a plan, and the resume gate binds it.
# 1.103 stores the pack's functions, and each distinct calculation of an expression once where its written-out
# tree could not say which random draws are shared, or would be too large. No identity of an earlier pack changes.
# 1.104 stores each level's movement attachments and binds the programs they name into the transition
# schedule and a movement_hash, both null without space. The resume gate covers them.
# 1.105 types agent_id as an agent_ref. An expression that did arithmetic on it no longer compiles.
# 1.106 drops the experiment_name from the experiment declaration, so experiment_hash moves. An older artifact can
# also hold a `sample` parameter, a claim `clamp` or an active clock that a compile now refuses. It also binds the
# effect semantics into effects_hash in a pack that defines effects. A `q` head or `flat_mlp` encoder with no hidden
# layers stores no layer settings, so its brain_hash moves. Brains with layers and dueling heads keep theirs.
COMPILED_SCHEMA_VERSION = "1.106"

_UNIVERSE_PRODUCT_FIELDS: tuple[str, ...] = (
    "compiled_schema_version",
    "metadata",
    "compiled_vfs_profiles",
    "compiled_effect_catalog",
    "effect_expressions",
    "vfs_evaluation_marks",
    "experiment_dir",
    "source_map",
    "all_levels",
)
"""Every top-level key ``to_dict`` writes. A payload with a key outside this set is a foreign or stale artifact."""

_LEVEL_PRODUCT_FIELDS = (
    "level_name",
    "level_expressions",
    "level_commands",
    "terminal_program",
    "legality_program",
    "reward_program",
    "practice_program",
    "candidate_program",
    "group_table",
    "token_spec",
    "token_type_schema_hash",
    "layout_hash",
    "action_metadata",
    "runtime_action_space",
    "action_schema_hash",
    "transition_graph_hash",
    "vfs_hash",
    "affordance_metadata",
    "observation_schema_hash",
    "vfs_variables",
    "variable_schema_hash",
    "token_advisories",
    "binding_degradations",
    "identity_keys",
)
"""Every non-family key ``to_dict`` writes under ``all_levels``."""


def compiled_universe_fields() -> tuple[str, ...]:
    """Every top-level key ``to_dict`` writes. Read at call time: the family registry is open."""
    return (*_UNIVERSE_PRODUCT_FIELDS, *artifact_family_fields(False))


def compiled_level_fields() -> tuple[str, ...]:
    """Every key ``to_dict`` writes for one level. Read at call time: the family registry is open."""
    return (*_LEVEL_PRODUCT_FIELDS, *artifact_family_fields(True))


@dataclass(frozen=True)
class CompiledVFSProfiles:
    """Compiled VFS profiles (global, agent, item)."""

    global_profile: CompiledGlobalProfile | None = None
    # A compiled agent profile is a CompiledGlobalProfile: both compile through
    # VFSProfileCompiler.compile_profile (townlet/universe/compilers/vfs.py).
    agent_profile: CompiledGlobalProfile | None = None
    item_profiles: dict[str, CompiledItemProfile] | None = None

    def __post_init__(self):
        # Make item_profiles immutable
        if self.item_profiles is None:
            object.__setattr__(self, "item_profiles", {})


@dataclass(frozen=True)
class CompiledUniverse:
    """An owned, checked pack. Readers bind a detached view of the selected level.

    A frozen dataclass alone cannot protect nested Pydantic models, mutable
    substrate tensors or expression trees. Keep the executable graph private,
    take ownership on publication and copy mutable products out at binding.
    """

    # Pack-scope facts and provenance. Every per-level product lives only in `all_levels`;
    # a level's public shape is `level_summary(name)`.
    metadata: UniverseMetadata
    source_map: SourceMap

    _family_values: FamilyValues
    _family_hashes: FamilyHashes
    _all_levels: dict[str, CompiledUniverse.LevelMetadata]
    _effect_expressions: dict[str, Expr]
    _effect_commands: dict[str, tuple[CommandNode, ...]]

    @property
    def family_values(self) -> FamilyValues:
        return deepcopy(self._family_values)

    @property
    def family_hashes(self) -> FamilyHashes:
        return self._family_hashes.copy()

    @property
    def all_levels(self) -> Mapping[str, CompiledUniverse.LevelMetadata]:
        return _LevelViews(self._all_levels)

    @property
    def effect_expressions(self) -> dict[str, Expr]:
        return deepcopy(self._effect_expressions)

    @property
    def effect_commands(self) -> dict[str, tuple[CommandNode, ...]]:
        return deepcopy(self._effect_commands)

    experiment = RequiredConfig("experiment", ExperimentConfig)
    evaluation_worlds = RequiredConfig("evaluation_worlds", EvaluationWorlds)
    stratum = RequiredConfig("stratum", StratumConfig)
    groups = PACK_GROUPS
    actions = RequiredConfig("actions", ActionsConfig)

    @property
    def declared_variables(self) -> VariablesConfig:
        return lowered_variables(self.family_values)

    declared_effects = PACK_EFFECTS
    pack_brain = OptionalConfig("brain", BrainConfig)
    presentation = OptionalConfig("presentation", PresentationConfig)

    @property
    def items_catalog(self) -> ItemsCatalogConfig | None:
        return lowered_items(self.family_values)

    # Compiled VFS profiles (experiment-level artifact)
    _compiled_vfs_profiles: CompiledVFSProfiles | None = None

    @property
    def compiled_vfs_profiles(self) -> CompiledVFSProfiles | None:
        return deepcopy(self._compiled_vfs_profiles)

    # Pack-scoped effect programs (derived, not serialized)
    _compiled_effect_catalog: EffectCatalog | None = None

    @property
    def compiled_effect_catalog(self) -> EffectCatalog | None:
        return deepcopy(self._compiled_effect_catalog)

    # Temporal history requirements for VFS expressions
    _vfs_history_spec: dict[str, int] | None = None

    @property
    def vfs_history_spec(self) -> dict[str, int] | None:
        return deepcopy(self._vfs_history_spec)

    # Marks for which VFS expression variables are evaluated (for mark-and-sweep evaluation).
    # Derived from exposure (profile exposed_to, plus overlay observable), not observation
    # directly — the field is named for what it does.
    _vfs_evaluation_marks: dict[str, set[str]] | None = None
    # Format: {"global": {"day_count", "is_night"}, "agent": {"motivation"}}

    @property
    def vfs_evaluation_marks(self) -> dict[str, set[str]] | None:
        return deepcopy(self._vfs_evaluation_marks)

    # Provenance
    experiment_dir: Path | None = None
    pack_brain_hash = FamilyHash("pack_brain_hash")
    experiment_hash = FamilyHash("experiment_hash")
    evaluation_worlds_hash = FamilyHash("evaluation_worlds_hash")
    stratum_hash = FamilyHash("stratum_hash")
    groups_hash = FamilyHash("groups_hash")
    actions_hash = FamilyHash("actions_hash")
    items_hash = FamilyHash("items_hash")
    variables_hash = FamilyHash("variables_hash")
    effects_hash = FamilyHash("effects_hash")

    def resume_family_hashes_for_level(self, level_name: str) -> FamilyHashes:
        """Select the registered resume families, not launch settings."""
        level = self._level(level_name)
        return {
            field.key: (level.family_hashes if field.stored_at_level else self._family_hashes)[field.key]
            for level_scope in (False, True)
            for field in checkpoint_fields(level_scope)
            if field.role is Role.GATES_RESUME
        }

    def resume_hash_for_level(self, level_name: str) -> str:
        """Bind the native world to the registered resume families."""
        return resume_gate_hash(self.resume_family_hashes_for_level(level_name))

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
        # Derived from the effects declaration and its source origins, never encoded directly.
        execution_limits: ExecutionLimits | None
        spawn_program: ItemsAppearanceConfig | None
        terminal_program: CompiledTerminals
        legality_program: CompiledLegality
        reward_program: CompiledRewards
        practice_program: PracticeProgram | None
        candidate_program: CandidateProgram | None
        # Derived from family_values and the variable declarations, never encoded directly.
        settings: LevelConfig

        substrate: SpatialSubstrate
        authored_settings = AUTHORED_LEVEL
        arena = LEVEL_ARENA
        arena_hash = FamilyHash("arena_hash")

        brain = RequiredConfig("brain", BrainConfig)
        affordances = RequiredConfig("affordances", AffordancesConfig)
        rules = OptionalConfig("rules", RulesConfig)
        drive = RequiredConfig("drive", DriveConfig)
        learner = RequiredConfig("learner", LearnerConfig)
        run = RequiredConfig("run", RunConfig)
        evaluation = RequiredConfig("evaluation", EvaluationConfig)
        measures = LEVEL_MEASURES
        movement = LEVEL_MOVEMENT
        practice = LEVEL_PRACTICE
        candidate = LEVEL_CANDIDATE

        @property
        def progress_declaration(self) -> MeasureConfig | None:
            name = self.settings.progress_measure
            if name is None:
                return None
            if self.measures is None or name not in self.measures.measures:
                raise ValueError(f"Missing declared progress measure {name!r}")
            return self.measures.measures[name]

        def measure_identity(self, name: str) -> dict[str, Any]:
            """The declared measure in plain values, with what each function call stands for."""
            assert self.measures is not None
            measure = measure_as_written(self.measures.measures[name], name, self.level_name, self.level_expressions)
            return measure.model_dump(mode="json")

        items_appearance = OptionalConfig("items_appearance", ItemsAppearanceConfig)

        @property
        def brain_replaced(self) -> bool:
            return "brain" in self.replacements

        # The token observation artifact and its transfer/layout contracts.
        _group_table: GroupTable

        @property
        def group_table(self) -> GroupTable:
            """A detached view. Frozen Pydantic fields can still contain mutable lists."""
            return deepcopy(self._group_table)

        token_spec: TokenSpec
        token_type_schema_hash: str
        layout_hash: str
        action_metadata: ActionSpaceMetadata
        runtime_action_space: RuntimeActionSpace
        action_schema_hash: str
        transition_graph_hash: str
        transition_schedule: VTCTransitionSchedule
        vfs_hash: str
        affordance_metadata: AffordanceMetadata
        observation_schema_hash: str
        vfs_variables: tuple[VariableDef, ...]
        variable_schema_hash: str
        drive_hash = FamilyHash("drive_hash")
        level_hash = FamilyHash("level_hash")
        affordances_hash = FamilyHash("affordances_hash")
        learner_hash = FamilyHash("learner_hash")
        run_hash = FamilyHash("run_hash")
        evaluation_hash = FamilyHash("evaluation_hash")
        measures_hash = FamilyHash("measures_hash")
        movement_hash = FamilyHash("movement_hash")
        practice_hash = FamilyHash("practice_hash")
        candidate_hash = FamilyHash("candidate_hash")
        items_appearance_hash = FamilyHash("items_appearance_hash")
        brain_hash = FamilyHash("brain_hash")
        token_advisories: tuple[str, ...]
        binding_degradations: tuple[BindingDegradation, ...]
        #: Per token type, the declared thing each slot (static types) or catalog entry stands for.
        identity_keys: Mapping[str, tuple[IdentityKey, ...]]

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_map", self.source_map.sealed())
        object.__setattr__(self, "_family_values", deepcopy(self._family_values))
        object.__setattr__(self, "_family_hashes", self._family_hashes.copy())
        object.__setattr__(self, "_all_levels", {name: _clone_level(level) for name, level in self._all_levels.items()})
        object.__setattr__(self, "_effect_expressions", deepcopy(self._effect_expressions))
        object.__setattr__(self, "_effect_commands", deepcopy(self._effect_commands))
        object.__setattr__(self, "_compiled_vfs_profiles", deepcopy(self._compiled_vfs_profiles))
        object.__setattr__(self, "_compiled_effect_catalog", deepcopy(self._compiled_effect_catalog))
        object.__setattr__(self, "_vfs_history_spec", deepcopy(self._vfs_history_spec))
        object.__setattr__(self, "_vfs_evaluation_marks", deepcopy(self._vfs_evaluation_marks))
        if not self._all_levels:
            raise ValueError("all_levels must be a non-empty dict of LevelMetadata")
        self._validate_level_names()
        self._validate_export_stamps()

    def _validate_level_names(self) -> None:
        """Keep the embedded level labels consistent before publication or export."""
        for name, level in self._all_levels.items():
            _require_level_name(name, level.level_name)

    def _validate_export_stamps(self) -> None:
        """Check shallow-mutable, context-free policy declarations at in-memory boundaries.

        The loader independently checks *all* family stamps with its complete checked
        expression tables. Export and clone need not parse declarations again.
        """
        pack_stamps: FamilyHashes = {}
        for family in scoped_families(False):
            if family.verify_on_export:
                field = family.hash_field(False)
                pack_stamps[field] = family.hash(self._family_values[family.key], HashContext({}, {}, None, None, {}), level=False)
        for name, level in self._all_levels.items():
            expected: FamilyHashes = {}
            context = HashContext({}, level.level_expressions, name, None, level.reward_program.written_as)
            for family in scoped_families(True):
                if not family.verify_on_export:
                    continue
                field = family.hash_field(True)
                digest = family.hash(level.family_values[family.key], context, level=True)
                expected[field] = digest
                if family.scope is Scope.PACK_REPLACEABLE_PER_LEVEL:
                    pack_field = family.hash_field(False)
                    if family.key not in level.replacements and digest != pack_stamps[pack_field]:
                        raise ValueError(f"Compiled universe level {name!r} inherited {family.key} disagrees with {pack_field}")
            # Resolution preserves every field except the authored clock link.
            # Compare that link to its checked period, never to a second stored literal.
            for setting in AuthoredLevelConfig.model_fields:
                declared = getattr(level.authored_settings, setting)
                if isinstance(declared, ClockReference):
                    world = WORLD_VARIABLES.read(self._family_values)
                    for variable in world.declarations:
                        if variable.id == declared.period_of and variable.normalization is not None:
                            declared = variable.normalization.period
                            break
                if getattr(level.settings, setting) != declared:
                    raise ValueError(f"Compiled universe level {name!r} {setting} disagrees with its declaration")
            bind_progress_measure(level.family_values, expected, context)
            _require_hashes(level.family_hashes, expected, prefix=f"all_levels.{name}.")
        _require_hashes(self._family_hashes, pack_stamps, prefix="")

    def exploration_policy_for_level(self, level_name: str) -> ResolvedExplorationPolicy:
        level = self._level(level_name)
        progress = level.progress_declaration
        return resolve_exploration_policy(
            level.learner.intrinsic,
            behaviour=level.learner.behaviour,
            worlds=level.run.identity.worlds,
            progress_measure=level.settings.progress_measure,
            progress_better=progress.better if progress is not None else None,
        )

    @property
    def available_levels(self) -> list[str]:
        return sorted(self._all_levels)

    def _level(self, level_name: str) -> CompiledUniverse.LevelMetadata:
        if level_name not in self._all_levels:
            raise ValueError(f"Level '{level_name}' not found. Available: {list(self._all_levels)}")
        return self._all_levels[level_name]

    def get_level(self, level_name: str) -> CompiledUniverse.LevelMetadata:
        """Bind one independent reader or runtime to this level."""
        return _clone_level(self._level(level_name))

    def family_hashes_for_level(self, level_name: str) -> FamilyHashes:
        """Read checkpoint stamps without materialising a level's executable products."""
        return self._level(level_name).family_hashes.copy()

    def group_table(self, level_name: str) -> GroupTable:
        """The stored level table. Deserialization independently rebuilds and verifies it."""
        return self._level(level_name).group_table

    def with_run_seed(self, level_name: str, seed: int) -> CompiledUniverse:
        """The launch view of this artifact whose selected level runs on an explicit seed.

        Only that level's ``run.identity.seed`` and its ``run_hash`` change, to exactly what a
        pack declaring this seed compiles to. Nothing is written: the pack, its ``config_hash``,
        every other family and every other level stay as compiled. The rule that a level's
        evaluation seed differs from its training seed is applied to the selected seed.
        """
        level = self._level(level_name)
        declared = level.run.identity
        if type(seed) is not int or seed < 0:
            raise ValueError(f"A run seed must be a non-negative integer, got {seed!r}")
        if seed == level.evaluation.seed:
            raise ValueError(
                f"Level '{level_name}': run seed {seed} must differ from evaluation.seed ({level.evaluation.seed}); "
                "held-out evaluation never shares the training seed."
            )
        run = RunConfig(
            identity=RunIdentityConfig(seed=seed, worlds=declared.worlds, episodes=declared.episodes),
            envelope=level.run.envelope,
        )
        family = next(candidate for candidate in scoped_families(True) if candidate.key == "run")
        field = family.hash_field(True)
        selected = replace(
            level,
            family_values={**level.family_values, family.key: run},
            family_hashes={**level.family_hashes, field: family.hash(run, HashContext({}, {}, level_name, None, {}), level=True)},
        )
        return replace(self, _all_levels={**self._all_levels, level_name: selected})

    def level_summary(self, level_name: str) -> LevelSummary:
        """The public shape of one level, derived from its compiled products."""
        level = self._level(level_name)
        affordances = level.affordance_metadata.affordances
        ticks_per_day = 0
        if self.stratum.stratum.temporal_support == "enabled" and level.settings.active_temporal:
            day_length = level.settings.day_length
            if day_length is None or day_length <= 0:
                raise ValueError(
                    "level.day_length is required when temporal support is enabled and active_temporal=true. " f"Level: {level_name}"
                )
            ticks_per_day = day_length
        return LevelSummary(
            level_name=level_name,
            affordance_count=len(affordances),
            affordance_ids=tuple(affordance.id for affordance in affordances),
            affordance_id_to_index={affordance.id: index for index, affordance in enumerate(affordances)},
            action_count=level.action_metadata.total_actions,
            observation_dim=level.token_spec.total_dims,
            grid_cells=level.substrate.get_capacity(),
            ticks_per_day=ticks_per_day,
        )

    def clone(self) -> CompiledUniverse:
        """Publication takes fresh ownership of every mutable input."""
        return replace(self, metadata=deepcopy(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        """Convert to a serialization-friendly dictionary."""
        self._validate_level_names()
        self._validate_export_stamps()
        return {
            "compiled_schema_version": COMPILED_SCHEMA_VERSION,
            "metadata": _dataclass_to_plain(self.metadata),
            **encode_families(self._family_values, self._family_hashes, frozenset(), level=False),
            "compiled_vfs_profiles": (
                _serialize_vfs_profiles(self._compiled_vfs_profiles) if self._compiled_vfs_profiles is not None else None
            ),
            "compiled_effect_catalog": (
                _serialize_effect_catalog(self._compiled_effect_catalog, self._effect_commands)
                if self._compiled_effect_catalog is not None
                else None
            ),
            "effect_expressions": {key: encode_expr(expr, root=self.experiment_dir) for key, expr in self._effect_expressions.items()},
            "vfs_evaluation_marks": (_serialize_evaluation_marks(self._vfs_evaluation_marks)),
            "experiment_dir": None if self.experiment_dir is None else str(self.experiment_dir),
            "source_map": self.source_map.to_plain(self.experiment_dir),
            "all_levels": {
                name: {
                    "level_name": meta.level_name,
                    "level_expressions": {key: encode_expr(expr, root=self.experiment_dir) for key, expr in meta.level_expressions.items()},
                    "level_commands": {key: encode_commands(nodes) for key, nodes in meta.level_commands.items()},
                    "terminal_program": meta.terminal_program.to_plain(),
                    "legality_program": meta.legality_program.to_plain(),
                    "reward_program": meta.reward_program.to_plain(),
                    "practice_program": None if meta.practice_program is None else meta.practice_program.to_plain(),
                    "candidate_program": None if meta.candidate_program is None else meta.candidate_program.to_plain(),
                    **encode_families(meta.family_values, meta.family_hashes, meta.replacements, level=True),
                    "group_table": _dataclass_to_plain(meta._group_table),
                    "token_spec": _serialize_token_spec(meta.token_spec),
                    "token_type_schema_hash": meta.token_type_schema_hash,
                    "layout_hash": meta.layout_hash,
                    "action_metadata": _serialize_action_metadata(meta.action_metadata),
                    "runtime_action_space": _dataclass_to_plain(meta.runtime_action_space),
                    "action_schema_hash": meta.action_schema_hash,
                    "transition_graph_hash": meta.transition_graph_hash,
                    "vfs_hash": meta.vfs_hash,
                    "affordance_metadata": _dataclass_to_plain(meta.affordance_metadata),
                    "observation_schema_hash": meta.observation_schema_hash,
                    "vfs_variables": [var.model_dump(mode="json") for var in meta.vfs_variables],
                    "variable_schema_hash": meta.variable_schema_hash,
                    "token_advisories": list(meta.token_advisories),
                    "binding_degradations": [degradation.to_plain() for degradation in meta.binding_degradations],
                    "identity_keys": _plain_identity_keys(meta.identity_keys),
                }
                for name, meta in self._all_levels.items()
            },
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CompiledUniverse:
        """Create CompiledUniverse from a dictionary produced by to_dict/save_to_cache."""
        from townlet.universe.compilers.actions import ActionCompiler
        from townlet.universe.compilers.artifact import (
            bind_stored_expressions,
            pack_registry_variables,
            rebuild_profiles,
            recheck_declarations,
            require_product,
            validate_stored_commands,
        )
        from townlet.universe.compilers.effects import EffectsCompiler, level_command_prefixes
        from townlet.universe.compilers.functions import pack_functions, pack_programs
        from townlet.universe.compilers.metadata import SCHEMA_VERSION, MetadataCompiler
        from townlet.universe.compilers.observation import ObservationCompiler, declared_traits
        from townlet.universe.compilers.vfs import VFSCompiler, compile_item_spawn_conditions
        from townlet.universe.error_codes import ErrorCode
        from townlet.universe.errors import CompilationError, CompilationErrorCollector, refused_writes

        _validate_compiled_schema_version(payload, source="dictionary")
        known_fields = compiled_universe_fields()
        _refuse_unknown_fields(payload, known_fields, field_name="compiled universe")
        for field_name in known_fields:
            _required_field(payload, field_name)

        pack_values, stored_pack_hashes, _ = decode_families(payload, "compiled universe", level=False)
        stored_metadata = _required_mapping(payload, "metadata")
        _require_exact_keys(stored_metadata, {member.name for member in fields(UniverseMetadata)}, field_name="metadata")
        experiment_dir = _experiment_dir(_required_field(payload, "experiment_dir"))
        source_map = SourceMap.from_plain(_required_mapping(payload, "source_map"), experiment_dir)
        raw_levels = _required_mapping(payload, "all_levels")
        level_families = {}
        for name in raw_levels:
            level_field = f"all_levels.{name}"
            meta = _required_mapping(raw_levels, level_field)
            level_fields = compiled_level_fields()
            _refuse_unknown_fields(meta, level_fields, field_name=level_field)
            for field_name in level_fields:
                _required_field(meta, f"{level_field}.{field_name}")
            _require_level_name(name, meta["level_name"])
            level_families[name] = decode_families(meta, level_field, level=True)

        variables = lowered_variables(pack_values)
        lowered_items(pack_values)
        clock_errors = CompilationErrorCollector(stage="Compiled universe clock declaration")
        clocks = collect_clock_periods(
            variables,
            _required_mapping(payload, "variables")["declarations"],
            functions=pack_functions(pack_values, source_map, Path(".") if experiment_dir is None else experiment_dir),
            at=lambda pointer: Origin.synthetic(f"variables.{pointer}", pointer),
            errors=clock_errors,
        )
        try:
            clock_errors.check_and_raise()
        except CompilationError as exc:
            raise ValueError(str(exc)) from exc
        levels: dict[str, ParsedLevel] = {}
        for name, (values, _, _) in level_families.items():
            authored = AUTHORED_LEVEL.read(values)
            try:
                resolved = clocks.resolve(authored)
            except ValueError as exc:
                raise ValueError(f"Compiled universe cache field 'all_levels.{name}.level': {exc}") from exc
            levels[name] = ParsedLevel(name, values, resolved)
        declarations = ParsedPack(
            family_values=pack_values,
            levels=levels,
            experiment_dir=Path(".") if experiment_dir is None else experiment_dir,
            source_map=source_map,
        )
        stratum = declarations.stratum.stratum
        substrates = {name: SubstrateFactory.build(stratum.substrate, level.arena) for name, level in levels.items()}
        checked = recheck_declarations(declarations, substrates)
        compiled_vfs_profiles = rebuild_profiles(declarations, checked.sites)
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
        try:
            pack_programs(declarations.function_library, sources)
        except CompilationError as exc:
            raise ValueError(f"Compiled universe cache field 'functions' cannot be rebuilt: {exc}") from exc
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
        compiled_effect_catalog = effects_compiler.lower_catalog(
            effect_metadata,
            effects_compiler.build_symbols(
                collections=declarations.groups.collections,
                variables=pack_registry_variables(declarations),
                compiled_vfs_profiles=compiled_vfs_profiles,
                expressions=sources,
                time_enabled=time_enabled,
            ),
            effect_expressions,
            effect_commands,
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
                level.settings.enabled_actions,
                level.affordances,
                items,
                declarations.action_label_overrides,
                level_name=name,
                source_map=source_map,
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
                affordances=[affordance.name for affordance in level.affordances.affordances],
                deployed=level.settings.enabled_affordances,
            )
            serialized_variables = [var.model_dump(mode="json") for var in vfs_variables]
            require_product(meta["vfs_variables"], serialized_variables, field_name=f"{level_field}.vfs_variables")
            affordance_metadata = MetadataCompiler.build_affordance_metadata(level.affordances)
            require_product(
                meta["affordance_metadata"], _dataclass_to_plain(affordance_metadata), field_name=f"{level_field}.affordance_metadata"
            )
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
                {key: nodes for key, nodes in checked.commands.items() if key.startswith(level_command_prefixes(name))},
                field_name=f"{level_field}.level_commands",
            )
            try:
                movement = compile_movement(
                    declarations, level, tuple(action.name for action in level_runtime_action_space.actions), sources
                )
            except CompilationError as exc:
                raise ValueError(f"Compiled universe cache field '{level_field}.movement' cannot be rebuilt: {exc}") from exc
            try:
                level_schedule = lower_transition_schedule(
                    runtime_action_space=level_runtime_action_space,
                    level=level,
                    level_name=name,
                    vfs_variables=vfs_variables,
                    expression_profiles=expression_profiles,
                    checked=level_expressions,
                    movement=movement,
                )
            except VTCWriteRefusalError as exc:
                refusal = refused_writes(exc, source_map)
                raise ValueError(f"Compiled universe cache field '{level_field}' declares a refused write: {refusal}") from exc
            # The resolved hash cannot distinguish deliberate ordering from a
            # declaration that only happens to derive those same priorities.
            refusals = write_order_refusals(level_schedule, rule_sources=effective_rule_sources(level.rules))
            if refusals:
                conflict = refusals[0]
                raise ValueError(
                    f"{level_field}: {ErrorCode.VTC_WRITE_ORDER.value} on {conflict.target!r} in {conflict.phase!r}: "
                    f"{conflict.first} conflicts with {conflict.second}"
                )
            terminal_program = lower_terminals(level, level_expressions)
            require_product(meta["terminal_program"], terminal_program.to_plain(), field_name=f"{level_field}.terminal_program")
            legality_program = lower_legality(
                level, level_runtime_action_space, level_expressions, source_map=source_map, substrate=substrate
            )
            require_product(meta["legality_program"], legality_program.to_plain(), field_name=f"{level_field}.legality_program")
            try:
                reward_program = lower_rewards(declarations, name, terminal_program, source_map=source_map)
            except CompilationError as exc:
                raise ValueError(f"Compiled universe cache field '{level_field}.reward_program' cannot be rebuilt: {exc}") from exc
            require_product(meta["reward_program"], reward_program.to_plain(), field_name=f"{level_field}.reward_program")
            try:
                practice_program = lower_practice(level, level_expressions, declarations.variables)
            except CompilationError as exc:
                raise ValueError(f"Compiled universe cache field '{level_field}.practice_program' cannot be rebuilt: {exc}") from exc
            candidate_program = lower_candidate(level, level_expressions)
            for product, program in (("practice_program", practice_program), ("candidate_program", candidate_program)):
                require_product(meta[product], None if program is None else program.to_plain(), field_name=f"{level_field}.{product}")
            appearance = level.items_appearance
            context = HashContext(checked.sites, checked.levels[name], name, level_schedule, reward_program.written_as)
            hashes = level_hashes(values, context)
            for family in scoped_families(True):
                if family.scope is Scope.PACK_REPLACEABLE_PER_LEVEL and family.key not in replacements:
                    inherited = hashes.get(family.hash_field(True))
                    baseline = family.hash(pack_values[family.key], context, level=False)
                    if inherited != baseline:
                        raise ValueError(f"{level_field}: inherited {family.key} disagrees with {family.field(False)}")
            _require_hashes(stored_hashes, hashes, prefix=f"{level_field}.")
            group_table = derive_group_table(
                declarations=declarations.groups,
                affordances=level.affordances,
                items_catalog=items,
                compiled_vfs_profiles=compiled_vfs_profiles,
            )
            require_product(meta["group_table"], _dataclass_to_plain(group_table), field_name=f"{level_field}.group_table")
            stored_token_spec = _token_spec_from_plain(meta["token_spec"])
            try:
                token_spec, token_advisories, binding_degradations = observation_compiler.build_token_spec(
                    substrate,
                    level.affordances,
                    group_table,
                    effect_metadata,
                    vfs_variables,
                    declarations.brain_for_level(level),
                    arena=level.arena,
                    traits=declared_traits(declarations.variables, declarations.effects, level.affordances, declarations.groups),
                    enabled_affordances=level.settings.enabled_affordances,
                    partial_vision=level.settings.active_vision == "partial",
                    level_name=name,
                    source_map=source_map,
                )
            except CompilationError as exc:
                raise ValueError(f"Compiled universe cache field '{level_field}.token_spec' cannot be rebuilt: {exc}") from exc
            _verify_token_spec(name, stored_token_spec, token_spec)
            require_product(meta["token_spec"], _serialize_token_spec(token_spec), field_name=f"{level_field}.token_spec")
            require_product(meta["token_advisories"], list(token_advisories), field_name=f"{level_field}.token_advisories")
            require_product(
                meta["binding_degradations"],
                [degradation.to_plain() for degradation in binding_degradations],
                field_name=f"{level_field}.binding_degradations",
            )
            level_identity_keys = identity_keys(token_spec)
            require_product(meta["identity_keys"], _plain_identity_keys(level_identity_keys), field_name=f"{level_field}.identity_keys")
            all_levels[name] = CompiledUniverse.LevelMetadata(
                level_name=name,
                family_values=values,
                settings=level.settings,
                substrate=substrate,
                family_hashes=hashes,
                replacements=replacements,
                level_expressions=level_expressions,
                level_commands=level_commands,
                execution_limits=checked.execution_limits,
                interactions=effects_compiler.lower_interactions(
                    name,
                    level.affordances.affordances,
                    items,
                    declarations.actions.actions.custom_actions,
                    effects_compiler.build_symbols(
                        collections=declarations.groups.collections,
                        variables=vfs_variables,
                        compiled_vfs_profiles=compiled_vfs_profiles,
                        expressions=sources,
                        time_enabled=time_enabled,
                    ),
                    source_map=source_map,
                    checked=level_expressions,
                    commands=level_commands,
                    catalog=compiled_effect_catalog,
                ),
                terminal_program=terminal_program,
                legality_program=legality_program,
                reward_program=reward_program,
                practice_program=practice_program,
                candidate_program=candidate_program,
                spawn_program=(
                    None
                    if appearance is None
                    else compile_item_spawn_conditions(
                        appearance, checked=level_expressions, expressions=sources, source_map=source_map, level_name=name
                    )
                ),
                _group_table=group_table,
                token_spec=token_spec,
                token_type_schema_hash=_required_field(meta, f"all_levels.{name}.token_type_schema_hash"),
                layout_hash=_required_field(meta, f"all_levels.{name}.layout_hash"),
                action_metadata=level_action_metadata,
                runtime_action_space=level_runtime_action_space,
                action_schema_hash=_required_field(meta, f"all_levels.{name}.action_schema_hash"),
                transition_graph_hash=_required_field(meta, f"all_levels.{name}.transition_graph_hash"),
                transition_schedule=level_schedule,
                vfs_hash=_required_field(meta, f"all_levels.{name}.vfs_hash"),
                affordance_metadata=affordance_metadata,
                observation_schema_hash=_required_field(meta, f"all_levels.{name}.observation_schema_hash"),
                vfs_variables=vfs_variables,
                variable_schema_hash=_required_field(meta, f"all_levels.{name}.variable_schema_hash"),
                token_advisories=tuple(_required_field(meta, f"all_levels.{name}.token_advisories")),
                binding_degradations=binding_degradations,
                identity_keys=level_identity_keys,
            )

        try:
            universe_summary = MetadataCompiler.derive_universe_summary(
                declarations, all_levels, experiment_dir=declarations.experiment_dir
            )
        except CompilationError as exc:
            raise ValueError(str(exc)) from exc
        universe_summary["schema_version"] = SCHEMA_VERSION
        for field, value in universe_summary.items():
            field_name = f"metadata.{field}"
            require_product(_required_field(stored_metadata, field_name), _dataclass_to_plain(value), field_name=field_name)
        # A detached load cannot verify local freshness, but it can reject malformed
        # provenance before a cache lookup compares a timestamp or displays a path.
        for field in stored_metadata.keys() - universe_summary.keys():
            value = stored_metadata[field]
            if field == "config_mtime":
                if type(value) is not float or not isfinite(value):
                    raise ValueError("Compiled metadata.config_mtime requires a finite timestamp. Recompile the config pack.")
            elif not isinstance(value, str) or not value:
                raise ValueError(f"Compiled metadata.{field} requires a nonempty string. Recompile the config pack.")
        metadata = UniverseMetadata(**{**stored_metadata, **universe_summary})
        computed_pack_hashes = pack_hashes(pack_values, HashContext(checked.sites, checked.pack_operands, None, None, {}))
        _require_hashes(stored_pack_hashes, computed_pack_hashes, prefix="")
        compiled = CompiledUniverse(
            metadata=metadata,
            source_map=source_map,
            _family_values=pack_values,
            _family_hashes=computed_pack_hashes,
            _compiled_vfs_profiles=compiled_vfs_profiles,
            _effect_expressions=effect_expressions,
            _effect_commands=effect_commands,
            _vfs_history_spec=history_spec,
            _vfs_evaluation_marks=evaluation_marks,
            experiment_dir=experiment_dir,
            _all_levels=all_levels,
            _compiled_effect_catalog=compiled_effect_catalog,
        )
        _validate_compiled_product_hashes(compiled)
        _require_declaration_origins(source_map, payload, None)
        for name, level_payload in raw_levels.items():
            _require_declaration_origins(source_map, level_payload, name)
        return compiled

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


class _LevelViews(Mapping[str, CompiledUniverse.LevelMetadata]):
    """Expose names and lookups without eagerly copying sibling levels."""

    def __init__(self, levels: Mapping[str, CompiledUniverse.LevelMetadata]) -> None:
        self._levels = levels

    def __iter__(self) -> Iterator[str]:
        return iter(self._levels)

    def __len__(self) -> int:
        return len(self._levels)

    def __contains__(self, name: object) -> bool:
        return name in self._levels

    def __getitem__(self, name: str) -> CompiledUniverse.LevelMetadata:
        return _clone_level(self._levels[name])


def _clone_level(level: CompiledUniverse.LevelMetadata) -> CompiledUniverse.LevelMetadata:
    """Deep-copy one level; the two action products go through their own plain round trip.

    `ActionInfo` and `RuntimeAction` hold `costs` as a read-only mappingproxy, which
    `copy.deepcopy` cannot pickle. The artifact serializers already know how to take
    them apart and rebuild them, so a clone uses that path instead of sharing them.
    """
    memo: dict[int, Any] = {}
    return replace(
        level,
        **{
            field.name: deepcopy(getattr(level, field.name), memo)
            for field in fields(level)
            if field.name not in {"action_metadata", "runtime_action_space"}
        },
        action_metadata=_action_space_metadata_from_plain(_dataclass_to_plain(level.action_metadata)),
        runtime_action_space=_runtime_action_space_from_plain(_dataclass_to_plain(level.runtime_action_space)),
    )


def _plain_identity_keys(keys: Mapping[str, tuple[IdentityKey, ...]]) -> dict[str, list[dict[str, object]]]:
    return {type_name: [key.to_plain() for key in type_keys] for type_name, type_keys in keys.items()}


def _dataclass_to_plain(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json", exclude_unset=True)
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


def _require_declaration_origins(sources: SourceMap, payload: Mapping[str, Any], level: str | None) -> None:
    for family in scoped_families(level is not None):
        body = payload[family.field(level is not None)]
        if body is None:
            continue
        if family.dto_wrapper:
            body = body[family.key]
        if family.key == LEVEL_ARENA.key:
            # Lowered grids can replace an authored map or zone box with
            # generated cells. Only the wrapper is guaranteed to survive.
            body = {}
        if level is None:
            sources.require_declaration(family.key, body)
        else:
            sources.require_declaration(f"levels/{level}/{family.key}", body)


def _validate_compiled_schema_version(payload: Mapping[str, Any], *, source: str) -> None:
    schema_version = _required_field(payload, "compiled_schema_version")
    if schema_version != COMPILED_SCHEMA_VERSION:
        raise ValueError(
            f"Compiled universe schema mismatch for {source}: "
            f"found '{schema_version}', expected '{COMPILED_SCHEMA_VERSION}'. "
            f"Expression semantics are now {EXPRESSION_SEMANTICS_VERSION!r}: each `parallel` branch reads the values its group "
            "was entered with, not an earlier sibling's writes, and an effect hook reads `elapsed_ticks` and `duration_remaining` "
            "as exact ints, and `agent_id` is a reference and not a number. "
            f"Item appearance rules now follow {SPAWN_SEMANTICS_VERSION!r}: a refused periodic replacement waits a whole period "
            "and one random replacement tries one position. "
            f"Effects now follow {EFFECT_SEMANTICS_VERSION!r}: within each scope a world's effects tick oldest first. "
            "Check world layouts, event stops, brain reward bindings, measure selection and explicit payment rules. "
            "For packs predating 0.2.1 also migrate level.yaml, Q head settings and structure and item tokens. "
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
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise ValueError("Invalid compiled experiment_dir. Recompile the config pack.")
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
        if actual.catalog_contexts != expected.catalog_contexts:
            raise _token_coherence_error(level_name, f"{actual.type_name} catalog contexts disagree with rebuilt token_spec")
    if dict(stored.traits) != dict(rebuilt.traits):
        raise _token_coherence_error(level_name, "TokenSpec traits disagree with the traits rebuilt from the declarations")


def _validate_compiled_product_hashes(compiled: CompiledUniverse) -> None:
    profiles = compiled._compiled_vfs_profiles
    assert profiles is not None and profiles.item_profiles is not None
    expression_hash = compute_expression_schema_hash(global_profile=profiles.global_profile, agent_profile=profiles.agent_profile)
    for level_name, level in compiled._all_levels.items():
        if level.substrate.position_dim != compiled.metadata.position_dim:
            raise _token_coherence_error(
                level_name,
                f"arena substrate position rank {level.substrate.position_dim} does not match universe position rank "
                f"{compiled.metadata.position_dim}",
            )
        computed_hashes = {
            "action_schema_hash": compute_action_schema_hash(level.runtime_action_space.actions, level.level_expressions),
            "transition_graph_hash": identity(level.transition_schedule),
            "variable_schema_hash": compute_variable_schema_hash(level.vfs_variables, profiles.item_profiles),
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


def _serialize_token_spec(spec: TokenSpec) -> dict[str, Any]:
    """Serialize a TokenSpec to a msgpack-safe dict.

    `payload_features` are serialized with their derived coordinate widths: the artifact
    is self-describing, and `TokenTypeSchema.__post_init__` compares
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
                "catalog_contexts": [
                    {"context_ref": context.context_ref, "fixed_payload": list(context.fixed_payload)} for context in t.catalog_contexts
                ],
            }
            for t in spec.types
        ],
        "traits": {type_name: type_traits.to_plain() for type_name, type_traits in spec.traits.items()},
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
        {"encoding_version", "transport_version", "position_rank", "types", "traits"},
        field_name="token_spec",
    )
    position_rank = payload["position_rank"]
    if isinstance(position_rank, bool) or not isinstance(position_rank, int):
        raise ValueError(f"Compiled universe cache token_spec.position_rank must be an integer, got {position_rank!r}")
    if position_rank < 0:
        raise ValueError(f"Compiled universe cache token_spec.position_rank must be nonnegative, got {position_rank}")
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
                "catalog_contexts",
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

        raw_catalog_contexts = raw_entry["catalog_contexts"]
        if not isinstance(raw_catalog_contexts, list | tuple):
            raise ValueError(f"Compiled universe cache field '{type_field}.catalog_contexts' must be a sequence")
        catalog_contexts: list[TokenContext] = []
        for context_index, raw_context in enumerate(raw_catalog_contexts):
            context_field = f"{type_field}.catalog_contexts[{context_index}]"
            if not isinstance(raw_context, Mapping):
                raise ValueError(f"Compiled universe cache field '{context_field}' must be a mapping")
            _require_exact_keys(raw_context, {"context_ref", "fixed_payload"}, field_name=context_field)
            fixed_payload = raw_context["fixed_payload"]
            if not isinstance(fixed_payload, list | tuple):
                raise ValueError(f"Compiled universe cache field '{context_field}.fixed_payload' must be a sequence")
            catalog_contexts.append(TokenContext(context_ref=raw_context["context_ref"], fixed_payload=tuple(fixed_payload)))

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
                catalog_contexts=tuple(catalog_contexts),
            )
        )
    raw_traits = payload["traits"]
    if not isinstance(raw_traits, Mapping):
        raise ValueError("Compiled universe cache field 'token_spec.traits' must be a mapping")
    traits = {
        type_name: TypeTraits(tuple(entry["names"]), tuple(tuple(row) for row in entry["rows"])) for type_name, entry in raw_traits.items()
    }
    return TokenSpec(
        types=tuple(types),
        position_rank=position_rank,
        transport_version=transport_version,
        traits=traits,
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
        "bounds": None if var.bounds is None else list(var.bounds),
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
                "subject_disclosure": effect.subject_disclosure,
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
