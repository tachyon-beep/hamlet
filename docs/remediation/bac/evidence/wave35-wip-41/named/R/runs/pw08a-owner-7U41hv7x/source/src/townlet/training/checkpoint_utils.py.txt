"""Helpers for checkpoint metadata and secure loading."""

from __future__ import annotations

import fcntl
import hashlib
import logging
import math
import os
import pickle
import stat
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal

import torch

from townlet.config.exploration_policy import ExplorationRuntime, PreparedExplorationRestore
from townlet.universe.compiled import CompiledUniverse
from townlet.vfs.random_draws import VFSRandomness, VFSWorldContext

if TYPE_CHECKING:
    from townlet.config.world_roster import WorldAcceptedEpisode, WorldRecord
    from townlet.exploration.scoped_curiosity import CuriosityBank
    from townlet.exploration.world_curiosity_state import WorldCuriosityDescriptor

_DIGEST_SUFFIX = ".sha256"
_DIGEST_BUFFER_SIZE = 1024 * 1024  # 1 MiB chunks keep memory bounded

# WS-1 task 5: the single source of truth for the checkpoint payload format.
# Previously hardcoded as a magic `3` at two sites in demo/runner.py.
# 5: THE COMPACT TOKEN/REPLAY CUT (unit 3 M3 Task 4). Every nested population and
# replay artifact now carries only the compact observation ABI and validates before
# any runtime state is applied. The immediately previous version describes a different ABI.
# 7: persistent-lifetime VFS registry state (`vfs_persistent_state`) is part of resume.
# 8: `effects_hash` (pack scope) and `items_appearance_hash` (level scope) are stamped and
#    compared (compiler re-review N5): effect dynamics and spawn rules were outside every gate.
# 9: the counter-based VFS draw state (`vfs_random_state`: run seed and episode counter) is
#    part of resume, so a resumed run draws exactly what the original drew.
# 10: the actual ENV boundary and outer Torch RNG state accompany native children.
CHECKPOINT_FORMAT_VERSION = 10

# The complete DemoRunner artifact. Producers and both consumers share this one
# closed schema: only artifacts emitted by the current code are accepted.
DEMO_CHECKPOINT_KEYS = frozenset(
    {
        "version",
        "episode",
        "timestamp",
        "substrate_metadata",
        "population_state",
        "native_boundary",
        "curriculum_state",
        "affordance_layout",
        "vfs_persistent_state",
        "vfs_random_state",
        "agent_ids",
        "epsilon",
        "completed_live_agent_steps",
        "training_config",
        "config_dir",
        "primary_level",
        "action_dim",
        "meter_count",
        "observation_schema_hash",
        "drive_hash",
        "curriculum_hash",
        "bars_hash",
        "affordances_hash",
        "training_hash",
        "brain_hash",
        "pack_brain_hash",
        "vfs_hash",
        "token_type_schema_hash",
        "layout_hash",
        "experiment_hash",
        "stratum_hash",
        "environment_hash",
        "actions_hash",
        "items_hash",
        "variables_hash",
        "effects_hash",
        "items_appearance_hash",
    }
)

# The seven pack-scope content hashes. Four are `_compute_pydantic_hash` over the parsed
# declaration (compiler stage 1); `actions_hash`, `variables_hash` and `effects_hash` are
# canonical content (`townlet.vfs.schema_hashes`: expression text as its AST, and for
# `variables` a declaration moved between files does not move it). `items_hash` is None when
# the pack declares no item arena and `effects_hash` is None when it declares no effects;
# that None is a stamped value, and None-versus-value is a change like any other.
PACK_HASH_KEYS = (
    "experiment_hash",
    "stratum_hash",
    "environment_hash",
    "actions_hash",
    "items_hash",
    "variables_hash",
    "effects_hash",
)
_NULLABLE_PACK_HASH_KEYS = frozenset({"items_hash", "effects_hash"})
# The five per-level content hashes `assert_checkpoint_dimensions` hard-compares beside
# `drive_hash`. `items_appearance_hash` is None when the level declares no spawn rules.
LEVEL_HASH_KEYS = (
    ("curriculum_hash", "curriculum"),
    ("bars_hash", "bars"),
    ("affordances_hash", "affordances"),
    ("training_hash", "training"),
    ("items_appearance_hash", "items_appearance"),
)
_NULLABLE_LEVEL_HASH_KEYS = frozenset({"items_appearance_hash"})
SUBSTRATE_METADATA_KEYS = frozenset({"position_dim", "substrate_type"})

logger = logging.getLogger(__name__)


ScopedCuriosityLoadMode = Literal["initial", "live_episode", "completed_boundary", "private_initialized", "initialize_private"]
CuriosityConversionPolicy = Literal["fresh_private", "clone_learned_archive_pending"]
CuriosityRestoreCandidate = PreparedExplorationRestore


@dataclass(frozen=True, slots=True)
class ScopedCuriosityRestoreTarget:
    """Declared destination geometry and the actual authorities for preparation."""

    descriptor: WorldCuriosityDescriptor
    runtime: ExplorationRuntime
    curiosity_owner: CuriosityBank
    accepted: WorldAcceptedEpisode | None
    parent_restore: WorldRecord | None
    validate_parent_restore: Callable[..., None] | None


def prepare_scoped_curiosity_payload(
    payload: Mapping[str, Any],
    *,
    target_descriptor: ScopedCuriosityRestoreTarget,
    load_mode: ScopedCuriosityLoadMode,
    conversion_policy: CuriosityConversionPolicy | None,
) -> CuriosityRestoreCandidate:
    """Prepare current runtime state in its receiver's native, single-use custody.

    The returned capability is installed by the same runtime under its existing
    authority rules. For explicit conversion the owned source determines whether
    preparation establishes an initial or a private-initialized boundary.
    """
    if type(target_descriptor) is not ScopedCuriosityRestoreTarget or type(target_descriptor.runtime) is not ExplorationRuntime:
        raise ValueError("scoped restore requires a declared target and an actual exploration runtime")
    target = target_descriptor
    target.runtime.validate_restore_receiver(curiosity_owner=target.curiosity_owner)
    actual_descriptor = target.curiosity_owner.descriptor
    if type(target.descriptor) is not type(actual_descriptor) or target.descriptor != actual_descriptor:
        raise ValueError("scoped restore descriptor differs from the actual receiving BANK")
    prepared: object
    if load_mode == "initialize_private":
        if conversion_policy not in ("fresh_private", "clone_learned_archive_pending") or target.accepted is not None:
            raise ValueError("private initialization requires an explicit conversion policy and no active accepted episode")
        prepared = target.runtime.prepare_private_initialization(
            state=payload,
            initialization=conversion_policy,
            parent_restore=target.parent_restore,
            validate_parent_restore=target.validate_parent_restore,
        )
    else:
        if load_mode not in ("initial", "live_episode", "completed_boundary", "private_initialized") or conversion_policy is not None:
            raise ValueError("ordinary scoped restore requires a current boundary mode and no conversion policy")
        prepared = target.runtime.prepare_restore(
            state=payload,
            mode=load_mode,
            accepted=target.accepted,
            parent_restore=target.parent_restore,
            validate_parent_restore=target.validate_parent_restore,
        )
    if type(prepared) is not PreparedExplorationRestore:
        raise ValueError("scoped restore requires an actual prepared exploration candidate")
    target.runtime.restore_installation_outcome(prepared=prepared)
    return prepared


def latest_demo_checkpoint(directory: Path) -> tuple[int, Path] | None:
    """Locate the highest episode written by the demo checkpoint producer."""
    episodes: dict[int, Path] = {}
    for path in directory.glob("checkpoint_ep*.pt"):
        suffix = path.stem.removeprefix("checkpoint_ep")
        if not suffix.isascii() or not suffix.isdecimal():
            raise ValueError(f"Invalid checkpoint filename episode: {path.name!r}.")
        episode = int(suffix)
        if episode in episodes:
            raise ValueError(f"Ambiguous demo checkpoint files for episode {episode}")
        episodes[episode] = path
    if not episodes:
        return None
    latest = max(episodes)
    return latest, episodes[latest]


def _validate_checkpoint_format_version(checkpoint: Mapping[str, Any]) -> None:
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Demo checkpoint payload must be a mapping; got {type(checkpoint).__name__}.")
    version = checkpoint.get("version")
    if type(version) is not int or version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint version: {version}\n" f"Expected version {CHECKPOINT_FORMAT_VERSION}. Please retrain from scratch."
        )


def validate_demo_checkpoint_payload(checkpoint: Mapping[str, Any]) -> None:
    """Validate the exact current outer DemoRunner checkpoint schema."""
    _validate_checkpoint_format_version(checkpoint)

    checkpoint_keys = set(checkpoint)
    if checkpoint_keys != DEMO_CHECKPOINT_KEYS:
        missing = sorted(DEMO_CHECKPOINT_KEYS - checkpoint_keys)
        unknown = sorted(checkpoint_keys - DEMO_CHECKPOINT_KEYS)
        raise ValueError(
            "Demo checkpoint key set mismatch: "
            f"missing={missing}, unknown={unknown}. "
            "This checkpoint payload is no longer supported; retrain from scratch."
        )


def validate_demo_native_boundary(checkpoint: Mapping[str, Any], *, cuda_devices: tuple[int, ...]) -> None:
    """Check outer consistency without granting live restore authority.

    ENV validates the full world snapshot, and the receiving RNG owner validates
    generator compatibility before native child publication.
    """
    from townlet.training.native_rng import validate_native_rng_payload

    validate_demo_world_boundary(checkpoint)
    validate_native_rng_payload(checkpoint["native_boundary"]["rng_state"], cuda_devices=cuda_devices)


def validate_demo_world_boundary(checkpoint: Mapping[str, Any]) -> None:
    """Check that the outer VFS cursor and the native world describe one boundary."""
    boundary = checkpoint.get("native_boundary")
    if type(boundary) is not dict or set(boundary) != {"kind", "world_state", "rng_state"}:
        raise ValueError("Native boundary requires exact kind, world_state and rng_state fields")
    if type(boundary["kind"]) is not str or boundary["kind"] not in {"INITIAL", "COMPLETED"}:
        raise ValueError("Native boundary requires an explicit INITIAL or COMPLETED kind")
    world = boundary["world_state"]
    if type(world) is not dict or type(world.get("kind")) is not str or world["kind"] != boundary["kind"]:
        raise ValueError("Native boundary kind disagrees with its world snapshot")
    outer_vfs = checkpoint.get("vfs_random_state")
    world_vfs = world.get("vfs_random_context")
    _validate_current_vfs_random_state(outer_vfs)
    _validate_current_vfs_random_state(world_vfs)
    if outer_vfs != world_vfs:
        raise ValueError("Native boundary VFS context disagrees with the outer checkpoint")


def validate_demo_continuation_fields(checkpoint: Mapping[str, Any]) -> None:
    """Correlate externally reported progress and epsilon with the saved learner."""
    population = checkpoint["population_state"]
    ledger = population["clock_ledger"]
    if (
        checkpoint["episode"] != ledger["completed_batch_episodes"]
        or checkpoint["completed_live_agent_steps"] != ledger["eligible_transitions"]
        or checkpoint["epsilon"] != population["exploration_state"]["selector"]["epsilon"]
    ):
        raise ValueError("Runner continuation fields disagree with the actual native population state")


def _validate_current_vfs_random_state(state: Any) -> None:
    required = {"schema", "domain", "training_seed", "world_ids", "world_episode_seqs"}
    if (
        type(state) is not dict
        or any(type(key) is not str for key in state)
        or set(state) != required
        or type(state["schema"]) is not str
        or type(state["domain"]) is not str
        or type(state["world_ids"]) is not list
        or type(state["world_episode_seqs"]) is not list
    ):
        raise ValueError("Demo checkpoint vfs_random_state must be the exact current world RNG transport.")
    try:
        context = VFSWorldContext(
            training_seed=state["training_seed"],
            world_ids=tuple(state["world_ids"]),
            world_episode_seqs=tuple(state["world_episode_seqs"]),
        )
        VFSRandomness.validate_state(state, expected=context)
    except ValueError as error:
        raise ValueError("Demo checkpoint vfs_random_state must be a valid current world RNG transport.") from error


def validate_demo_checkpoint_runtime_fields(
    checkpoint: Mapping[str, Any],
    *,
    position_dim: int,
    substrate_type: str,
    num_agents: int,
) -> None:
    """Validate exact outer fields bound to the initialized runtime."""
    substrate_metadata = checkpoint["substrate_metadata"]
    if not isinstance(substrate_metadata, dict):
        raise ValueError("Demo checkpoint substrate_metadata must be a dictionary; " f"got {type(substrate_metadata).__name__}.")
    metadata_keys = set(substrate_metadata)
    if metadata_keys != SUBSTRATE_METADATA_KEYS:
        missing = sorted(SUBSTRATE_METADATA_KEYS - metadata_keys)
        unknown = sorted(metadata_keys - SUBSTRATE_METADATA_KEYS)
        raise ValueError(f"Demo checkpoint substrate_metadata key set mismatch: missing={missing}, unknown={unknown}.")

    checkpoint_position_dim = substrate_metadata["position_dim"]
    if isinstance(checkpoint_position_dim, bool) or not isinstance(checkpoint_position_dim, int):
        raise ValueError("Demo checkpoint substrate_metadata.position_dim must be an integer.")
    if checkpoint_position_dim != position_dim:
        raise ValueError(
            "Demo checkpoint substrate position_dim mismatch: " f"checkpoint={checkpoint_position_dim}, current={position_dim}."
        )

    checkpoint_substrate_type = substrate_metadata["substrate_type"]
    if not isinstance(checkpoint_substrate_type, str):
        raise ValueError("Demo checkpoint substrate_metadata.substrate_type must be a string.")
    if checkpoint_substrate_type != substrate_type:
        raise ValueError(
            "Demo checkpoint substrate type mismatch: " f"checkpoint={checkpoint_substrate_type!r}, current={substrate_type!r}."
        )

    agent_ids = checkpoint["agent_ids"]
    if not isinstance(agent_ids, list) or any(not isinstance(agent_id, str) for agent_id in agent_ids):
        raise ValueError("Demo checkpoint agent_ids must be a list of strings.")
    if len(agent_ids) != num_agents:
        raise ValueError(f"Demo checkpoint agent_ids length mismatch: checkpoint={len(agent_ids)}, current population={num_agents}.")

    epsilon = checkpoint["epsilon"]
    if isinstance(epsilon, bool) or not isinstance(epsilon, int | float) or not math.isfinite(float(epsilon)):
        raise ValueError("Demo checkpoint epsilon must be a finite number.")

    completed_live_agent_steps = checkpoint["completed_live_agent_steps"]
    if isinstance(completed_live_agent_steps, bool) or not isinstance(completed_live_agent_steps, int) or completed_live_agent_steps < 0:
        raise ValueError("Demo checkpoint completed_live_agent_steps must be a non-negative integer.")

    persistent_state = checkpoint["vfs_persistent_state"]
    if not isinstance(persistent_state, dict) or any(
        not isinstance(variable_id, str) or not isinstance(value, torch.Tensor) for variable_id, value in persistent_state.items()
    ):
        raise ValueError("Demo checkpoint vfs_persistent_state must be a dictionary of variable id to tensor.")

    _validate_current_vfs_random_state(checkpoint["vfs_random_state"])


def attach_universe_metadata(checkpoint: dict[str, Any], universe: CompiledUniverse) -> None:
    """Stamp every identity field `assert_checkpoint_identity` compares.

    `metadata.config_hash` is deliberately NOT stamped: it is the compile-cache
    fingerprint (raw file bytes under their pack-relative paths), so a comment edit or a
    file rename moves it while every semantic hash stays put. A field that is stamped
    and never compared is a lie in the checkpoint, and comparing this one would refuse
    transport-only edits; the semantic hashes below are the identity.

    Raises:
        ValueError: If universe is None
    """
    # LOW-05: Explicit None check for universe parameter
    if universe is None:
        raise ValueError("universe parameter cannot be None - compiled universe required for metadata attachment")

    level = universe.get_level(universe.metadata.primary_level)

    # D5. The only field separating two levels that collide on every content hash.
    # Stamped here; compared on resume by assert_checkpoint_identity (task 5).
    checkpoint["primary_level"] = universe.metadata.primary_level
    checkpoint["action_dim"] = level.action_metadata.total_actions
    checkpoint["meter_count"] = len(level.meter_metadata.meters)
    checkpoint["observation_schema_hash"] = level.observation_schema_hash
    checkpoint["drive_hash"] = level.drive_hash
    checkpoint["curriculum_hash"] = level.curriculum_hash
    checkpoint["bars_hash"] = level.bars_hash
    checkpoint["affordances_hash"] = level.affordances_hash
    checkpoint["training_hash"] = level.training_hash
    checkpoint["items_appearance_hash"] = level.items_appearance_hash
    checkpoint["brain_hash"] = universe.brain_hash
    # PDR-0027: the pack baseline beside the effective hash, so a lineage fork (a per-level
    # brain.yaml override) is stated at load time instead of discovered at runtime.
    checkpoint["pack_brain_hash"] = universe.pack_brain_hash
    checkpoint["vfs_hash"] = level.vfs_hash
    # The two TokenSpec hashes ARE the observation identity since the unit-3 cut.
    # `token_type_schema_hash` is the token-net transfer contract (payload-schema
    # contents, MAX_POSITION_RANK, VALUE_BLOCK_WIDTH via the feature names);
    # `layout_hash` is the flat-net contract (capacities, slot bindings, total_dims).
    checkpoint["token_type_schema_hash"] = level.token_type_schema_hash
    checkpoint["layout_hash"] = level.layout_hash
    # The seven pack-scope content hashes (hamlet-2dde1015fe; `variables_hash` from VFS
    # round-2 F5; `effects_hash` from the compiler re-review N5): a stratum, environment,
    # actions, experiment, items, variables or effects edit moves one of these even when no
    # level hash moves.
    for key in PACK_HASH_KEYS:
        checkpoint[key] = getattr(universe, key)


def _require_hash_match(checkpoint: Mapping[str, Any], key: str, current: str | None, subject: str) -> None:
    """Refuse unless ``checkpoint[key]`` is present and equal to ``current``.

    Presence is key presence, not non-None: a stamped ``None`` is a value (``items_hash``
    on a pack with no item arena), and None-versus-value is a change like any other.
    """
    if key not in checkpoint:
        raise ValueError(f"Checkpoint missing {key}; regenerate the checkpoint with the latest compiler.")
    stamped = checkpoint[key]
    if stamped != current:
        raise ValueError(
            f"Checkpoint {key} mismatch: checkpoint={_short(stamped)}, current={_short(current)}. "
            f"{subject} has changed since the checkpoint was created."
        )


def _short(value: object) -> str:
    return "None" if value is None else f"{str(value)[:16]}..."


def assert_checkpoint_token_type_schema_hash(checkpoint: Mapping[str, Any], universe: CompiledUniverse) -> None:
    """The TOKEN-NET checkpoint gate (token-obs spec §4): compare the TokenSpec
    type-schema hash — payload-schema CONTENTS (closed-vocabulary members,
    MAX_POSITION_RANK, VALUE_BLOCK_WIDTH, spelled out through the feature names) —
    so an engine vocabulary bump produces this banner, not a shape error deep in
    ``load_state_dict``. Deliberately NOT the layout hash: capacities and slot
    bindings are entity variation, which a token net absorbs by design.

    Used by token nets (``architecture.type='token_set'``).
    """
    level = universe.get_level(universe.metadata.primary_level)
    checkpoint_hash = checkpoint.get("token_type_schema_hash")
    if checkpoint_hash is None:
        raise ValueError("Checkpoint missing token_type_schema_hash; regenerate the checkpoint with the latest compiler.")
    if checkpoint_hash != level.token_type_schema_hash:
        raise ValueError(
            f"Checkpoint token_type_schema_hash mismatch: checkpoint={str(checkpoint_hash)[:16]}..., "
            f"current={level.token_type_schema_hash[:16]}... "
            "The engine's token payload schemas have changed since the checkpoint was created "
            "(a closed-vocabulary member, MAX_POSITION_RANK, or VALUE_BLOCK_WIDTH moved). "
            "Per-type encoder weights are not exchangeable across this boundary; retrain."
        )


def assert_checkpoint_layout_hash(checkpoint: Mapping[str, Any], universe: CompiledUniverse) -> None:
    """The FLAT-NET checkpoint gate capability (token-obs spec §5): compare the
    TokenSpec serialization-layout hash — type order, capacities, slot-binding
    identity, ``total_dims``. A flat reader's dims are positional, so a re-bound
    slot changes what a dim MEANS even at equal width; this hash is the contract
    that catches it. Since the unit-3 cut this is THE flat-reader observation gate:
    the obs-dim and field-uuid legs retired with their producer.
    """
    level = universe.get_level(universe.metadata.primary_level)
    checkpoint_hash = checkpoint.get("layout_hash")
    if checkpoint_hash is None:
        raise ValueError("Checkpoint missing layout_hash; regenerate the checkpoint with the latest compiler.")
    if checkpoint_hash != level.layout_hash:
        raise ValueError(
            f"Checkpoint layout_hash mismatch: checkpoint={str(checkpoint_hash)[:16]}..., "
            f"current={level.layout_hash[:16]}... "
            "The token serialization layout (type order, capacities, slot bindings, total_dims) "
            "has changed since the checkpoint was created. A flat network reads dims positionally "
            "and cannot ride a moved layout."
        )


def assert_checkpoint_dimensions(
    checkpoint: Mapping[str, Any],
    universe: CompiledUniverse,
    *,
    architecture_type: str | None = None,
) -> None:
    """Raise ValueError when checkpoint observation/action dims mismatch universe.

    ``architecture_type`` selects the observation gate (unit-3 cut):

    - ``"token_set"`` or ``"recurrent"``: the TokenSpec TYPE-SCHEMA hash —
      the token-native transfer contract.
      Capacities and slot bindings are entity variation a token net absorbs by design,
      so they are deliberately excluded.
    - anything else (a flat reader, ``None`` included): the LAYOUT hash — type order,
      capacities, slot-binding identity, ``total_dims``. A flat reader's dims are
      positional, so a re-bound slot changes what a dim MEANS at equal width.

    The obs-dim and order-sensitive field-uuid legs are GONE: their producer (the
    compiled ``ObservationSpec``) was deleted at the cut.

    Raises:
        ValueError: If universe is None or dimensions mismatch
    """
    # LOW-05: Explicit None check for universe parameter
    if universe is None:
        raise ValueError("universe parameter cannot be None - compiled universe required for dimension validation")

    level = universe.get_level(universe.metadata.primary_level)

    action_dim = checkpoint.get("action_dim")
    if action_dim is not None and action_dim != level.action_metadata.total_actions:
        raise ValueError(f"Checkpoint action_dim mismatch: checkpoint={action_dim}, current={level.action_metadata.total_actions}")

    if architecture_type in {"token_set", "recurrent"}:
        assert_checkpoint_token_type_schema_hash(checkpoint, universe)
    else:
        assert_checkpoint_layout_hash(checkpoint, universe)

    # CRIT-06: Validate drive_hash to ensure reward function consistency
    checkpoint_drive_hash = checkpoint.get("drive_hash")
    if checkpoint_drive_hash is None:
        raise ValueError("Checkpoint missing drive_hash; regenerate the checkpoint with the latest compiler.")
    if level.drive_hash is None:
        raise ValueError("Universe missing drive_hash; ensure DAC config is compiled.")
    if checkpoint_drive_hash != level.drive_hash:
        raise ValueError(
            f"Checkpoint drive_hash mismatch: checkpoint={checkpoint_drive_hash[:16]}..., "
            f"current={level.drive_hash[:16]}... "
            "The reward function configuration has changed since the checkpoint was created."
        )

    # HIGH-05: Validate brain_hash to ensure network architecture consistency
    checkpoint_brain_hash = checkpoint.get("brain_hash")
    if checkpoint_brain_hash is None:
        raise ValueError("Checkpoint missing brain_hash; regenerate the checkpoint with the latest compiler.")
    if universe.brain_hash is None:
        raise ValueError("Universe missing brain_hash; ensure the brain config is compiled.")
    if checkpoint_brain_hash != universe.brain_hash:
        raise ValueError(
            f"Checkpoint brain_hash mismatch: checkpoint={checkpoint_brain_hash[:16]}..., "
            f"current={universe.brain_hash[:16]}... "
            "The network architecture configuration has changed since the checkpoint was created."
        )

    # WS-1 task 4: the per-level content hashes. Computed and serialized since the
    # compiler was written, compared by nobody until now — a level's bars/affordances/
    # curriculum/training could change under a checkpoint with no signal at all.
    # These copy the drive_hash pattern deliberately: missing on either side RAISES.
    # Do not reintroduce an `if universe.<x> is not None` escape; that is what made the
    # brain_hash guard above vacuous on one side. `items_appearance_hash` is the one
    # nullable leg: None is the stamped value of a level with no spawn rules, and
    # None-versus-digest is a changed world (rules appeared or vanished).
    for key, description in LEVEL_HASH_KEYS:
        current = getattr(level, key)
        if current is None and key not in _NULLABLE_LEVEL_HASH_KEYS:
            raise ValueError(f"Universe missing {key}; recompile the config pack.")
        _require_hash_match(checkpoint, key, current, f"The {description} configuration")


def assert_checkpoint_pack_hashes(checkpoint: Mapping[str, Any], universe: CompiledUniverse) -> None:
    """Hard-compare the seven pack-scope content hashes (hamlet-2dde1015fe, findings F2).

    Grid size is pack scope and no level can override it, so a `stratum.yaml` edit —
    `boundary: clamp -> wrap`, `distance_metric: manhattan -> chebyshev` — moves no level
    hash and no token layout, and before this leg resumed silently into a world whose wall
    behaviour the policy never learned. Same for `environment`, `actions`, `experiment`,
    `items` and `variables`: each is a declaration the universe was compiled from, so each
    is identity. `variables_hash` is content, not transport: the declaration may live in
    any file, and a hidden variable's `semantic_type` or expression text is as much a part
    of it as an exposed one's normalization.

    `items_hash` and `effects_hash` are nullable (no item arena, no effects declared).
    ``None`` on one side and a digest on the other IS a changed world: a catalog appeared or
    vanished. There is no ``universe.items_hash is None`` escape here on purpose.
    """
    for key in PACK_HASH_KEYS:
        current = getattr(universe, key)
        if current is None and key not in _NULLABLE_PACK_HASH_KEYS:
            raise ValueError(f"Universe missing {key}; recompile the config pack.")
        _require_hash_match(checkpoint, key, current, f"The pack-scope {key.removesuffix('_hash')} declaration")


def surface_brain_lineage(checkpoint: Mapping[str, Any]) -> None:
    """State a brain-lineage fork BEFORE the artifact is used (PDR-0027).

    Legibility, not validation: assert_checkpoint_dimensions still enforces effective
    brain_hash equality for resume. This makes the fork visible to a human loading an
    artifact whose brain diverges from its pack baseline.

    A checkpoint missing pack_brain_hash predates this stamp and RAISES — same rule as
    every other hash here (see the WS-1 task 4 comment in assert_checkpoint_dimensions:
    no `is not None` escapes). Pre-release, zero users: old checkpoints are regenerated,
    not accommodated.
    """
    pack_hash = checkpoint.get("pack_brain_hash")
    effective_hash = checkpoint.get("brain_hash")
    if pack_hash is None:
        raise ValueError("Checkpoint missing pack_brain_hash; regenerate the checkpoint with the latest compiler.")
    if pack_hash != effective_hash:
        logger.warning(
            "brain lineage fork: this checkpoint's effective brain (%s...) diverges from its "
            "pack baseline (%s...) at level %s — a per-level brain.yaml override. It is NOT "
            "interchangeable with unforked artifacts of the same pack (PDR-0027).",
            str(effective_hash)[:16],
            str(pack_hash)[:16],
            checkpoint.get("primary_level"),
        )


def assert_checkpoint_vfs_hash(checkpoint: Mapping[str, Any], universe: CompiledUniverse, *, force_new_vfs: bool) -> bool:
    """Validate checkpoint VFS identity before resume.

    Returns True when the checkpoint may be resumed. Returns False only for an explicit
    force-new-VFS branch request, meaning callers must start fresh and skip state load.
    """
    if universe is None:
        raise ValueError("universe parameter cannot be None - compiled universe required for VFS hash validation")

    level = universe.get_level(universe.metadata.primary_level)

    checkpoint_vfs_hash = checkpoint.get("vfs_hash")
    if checkpoint_vfs_hash is None:
        raise ValueError("Checkpoint missing vfs_hash; regenerate the checkpoint with the latest compiler.")

    if checkpoint_vfs_hash == level.vfs_hash:
        return True

    message = (
        f"Checkpoint vfs_hash mismatch: checkpoint={str(checkpoint_vfs_hash)[:16]}..., "
        f"current={level.vfs_hash[:16]}... "
        "Resume against a different VFS schema is a fork, not a continuation."
    )
    if force_new_vfs:
        logger.warning("%s Starting a new VFS branch without loading checkpoint state.", message)
        return False
    raise ValueError(f"{message} Re-run with --force-new-vfs to start a new VFS branch.")


def assert_checkpoint_identity(checkpoint: Mapping[str, Any], universe: CompiledUniverse, *, force_new_vfs: bool) -> bool:
    """The single identity gate every checkpoint consumer routes through.

    WS-1 task 5 (hamlet-1029f99f4b): both DemoRunner (training resume) and
    LiveInferenceServer (the serving path) call this, so a check added here is
    enforced on both paths at once. Do not hand-roll this chain at a call site.

    Composes, in order:
      1. format version — first, because a wrong-format checkpoint may lack
         ``vfs_hash`` entirely;
      1b. ``surface_brain_lineage`` (PDR-0027) — states a brain fork before any
         hash leg can raise; requires the ``pack_brain_hash`` stamp;
      2. ``assert_checkpoint_vfs_hash`` — the only leg that can return ``False``
         (the explicit force-new-VFS branch: start fresh, skip state load);
      3. ``assert_checkpoint_dimensions`` — action count, the architecture's
         observation contract, ``drive_hash``, effective ``brain_hash``, and the
         per-level content hashes of ``LEVEL_HASH_KEYS`` (``curriculum``, ``bars``,
         ``affordances``, ``training``, nullable ``items_appearance``);
      4. ``assert_checkpoint_pack_hashes`` — the pack-scope content hashes of
         ``PACK_HASH_KEYS`` (``experiment``, ``stratum``, ``environment``, ``actions``,
         nullable ``items``, ``variables``, nullable ``effects``), so a pack edit no
         level hash sees still refuses;
      5. ``primary_level`` equality (D5) — the only field separating two levels
         that collide on every content hash (see
         ``test_two_levels_collide_on_almost_every_identity_field``).

    Every leg is a hard refusal. There is no warning leg: a warning is the silent
    acceptance the Provenance-integrity guardrail forbids (PDR-0022), and
    ``metadata.config_hash`` — the cache fingerprint — is not stamped at all
    (see ``attach_universe_metadata``).

    Returns True when the checkpoint may be resumed. Every mismatch raises
    ValueError except the explicit force-new-VFS branch, which returns False.
    """
    _validate_checkpoint_format_version(checkpoint)
    if universe is None:
        raise ValueError("universe parameter cannot be None - compiled universe required for identity validation")

    # PDR-0027: state a lineage fork before any hash leg can raise about it. Placed after
    # the format gate on purpose — a wrong-format checkpoint lacks the stamp entirely, and
    # "unsupported version" is the honest first error there.
    surface_brain_lineage(checkpoint)

    if not assert_checkpoint_vfs_hash(checkpoint, universe, force_new_vfs=force_new_vfs):
        return False

    assert_checkpoint_dimensions(checkpoint, universe, architecture_type=universe.brain.architecture.type)
    assert_checkpoint_pack_hashes(checkpoint, universe)

    checkpoint_primary_level = checkpoint.get("primary_level")
    if checkpoint_primary_level is None:
        raise ValueError("Checkpoint missing primary_level; regenerate the checkpoint with the latest compiler.")
    if checkpoint_primary_level != universe.metadata.primary_level:
        raise ValueError(
            f"Checkpoint primary_level mismatch: checkpoint={checkpoint_primary_level}, "
            f"current={universe.metadata.primary_level}. "
            "A checkpoint trained at one level must not resume into a different level of the same pack."
        )

    return True


@dataclass(frozen=True)
class TokenRosterReport:
    """The loud cross-universe roster report (token-obs spec §4): what a token-net
    load actually did, both directions, never silently."""

    #: Type keys present on both sides — their encoder + type-embedding weights loaded.
    loaded_types: tuple[str, ...]
    #: Types the TARGET network has that the checkpoint lacks — left at fresh init.
    cold_started_types: tuple[str, ...]
    #: Types the CHECKPOINT has that the target network lacks — their weights dropped.
    dropped_types: tuple[str, ...]
    #: Non-per-type parameter keys (Q-head, aggregator projections) skipped because
    #: their shapes differ (e.g. a different action_dim) — left at fresh init.
    cold_started_modules: tuple[str, ...]

    @property
    def is_clean(self) -> bool:
        return not self.cold_started_types and not self.dropped_types and not self.cold_started_modules


def load_token_network_state_by_type(
    network: torch.nn.Module,
    source_state: Mapping[str, torch.Tensor],
) -> TokenRosterReport:
    """Load a token-native network state dict BY TYPE KEY (token-obs spec §4).

    Per-type encoders and type embeddings load for the INTERSECTION of type keys —
    the ``nn.ModuleDict`` keying is the transfer contract (a list indexed by roster
    position would re-bind weights silently). Both mismatch directions are reported
    loudly (warning log + the returned report). A shape mismatch on a SHARED type is
    a payload-schema mismatch — the checkpoint was written by an engine with
    different payload schemas — and REFUSES.

    Non-per-type parameters (aggregator projections, Q-head) transfer mechanically
    when shapes match; a shape mismatch there (a different action_dim or embed dim)
    cold-starts that module and is reported, because the Q-head's values encode the
    source universe's rewards and must be relearned anyway.
    """
    from townlet.agent.networks import RecurrentTokenQNetwork, TokenSetQNetwork

    if not isinstance(network, (TokenSetQNetwork, RecurrentTokenQNetwork)):
        raise ValueError(f"load_token_network_state_by_type requires a token-native Q-network, got {type(network).__name__}")

    def _type_of(key: str) -> str | None:
        for prefix in ("encoder.encoders.", "encoder.type_embeddings."):
            if key.startswith(prefix):
                return key[len(prefix) :].split(".", 1)[0]
        return None

    target_state = network.state_dict()
    target_types = set(network.token_type_names)
    source_types = {t for key in source_state if (t := _type_of(key)) is not None}

    loaded_types = tuple(sorted(target_types & source_types))
    cold_started_types = tuple(sorted(target_types - source_types))
    dropped_types = tuple(sorted(source_types - target_types))

    # A shared type is a single transferable encoder plus its embedding.
    # A partial encoder must never be reported as successfully loaded.
    shared = target_types & source_types
    expected = {key for key in target_state if _type_of(key) in shared}
    supplied = {key for key in source_state if _type_of(key) in shared}
    if expected != supplied:
        raise ValueError(
            f"Token payload-schema mismatch on shared types: missing parameters {sorted(expected - supplied)}, "
            f"unexpected parameters {sorted(supplied - expected)}"
        )

    merged: dict[str, torch.Tensor] = dict(target_state)
    cold_started_modules: list[str] = []
    for key, source_tensor in source_state.items():
        key_type = _type_of(key)
        if key_type is not None:
            if key_type not in target_types:
                continue  # dropped type — reported below
            target_tensor = target_state[key]
            if target_tensor.shape != source_tensor.shape:
                raise ValueError(
                    f"Token payload-schema mismatch on shared type {key_type!r}: parameter {key!r} is "
                    f"{tuple(source_tensor.shape)} in the checkpoint but {tuple(target_tensor.shape)} in the "
                    "current network. Payload widths are engine constants (spec §1: width is fixed per type "
                    "across all universes), so this checkpoint was written by an engine with different token "
                    "payload schemas. Refusing to load; retrain."
                )
            merged[key] = source_tensor
        else:
            target_tensor_or_none = target_state.get(key)
            if target_tensor_or_none is None or target_tensor_or_none.shape != source_tensor.shape:
                cold_started_modules.append(key)
                continue
            merged[key] = source_tensor

    # Two-way module loudness (task-9 review M2): a non-per-type parameter the TARGET
    # has but the checkpoint does not (e.g. attention projections loading from a mean
    # checkpoint) keeps its fresh init — that is a cold start and must be reported,
    # not silent.
    source_keys = set(source_state)
    for key in target_state:
        if _type_of(key) is None and key not in source_keys:
            cold_started_modules.append(key)
    cold_started_modules.sort()

    network.load_state_dict(merged)
    report = TokenRosterReport(
        loaded_types=loaded_types,
        cold_started_types=cold_started_types,
        dropped_types=dropped_types,
        cold_started_modules=tuple(cold_started_modules),
    )
    if not report.is_clean:
        logger.warning(
            "token-net roster mismatch at cross-universe load: loaded types %s; cold-started types "
            "(in network, not in checkpoint — fresh init) %s; dropped types (in checkpoint, not in "
            "network — weights discarded) %s; cold-started modules (shape mismatch, fresh init) %s.",
            list(report.loaded_types),
            list(report.cold_started_types),
            list(report.dropped_types),
            list(report.cold_started_modules),
        )
    return report


def _digest_path(checkpoint_path: Path) -> Path:
    return checkpoint_path.with_suffix(checkpoint_path.suffix + _DIGEST_SUFFIX)


def _compute_sha256(checkpoint_path: Path) -> str:
    digest = hashlib.sha256()
    with checkpoint_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_DIGEST_BUFFER_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def persist_checkpoint_digest(checkpoint_path: Path) -> str:
    """Compute and store the SHA256 digest alongside the checkpoint file."""

    digest = _compute_sha256(checkpoint_path)
    digest_path = _digest_path(checkpoint_path)
    digest_path.write_text(digest + "\n", encoding="utf-8")
    return digest


@contextmanager
def _demo_checkpoint_lock(directory: Path, *, operation: int) -> Iterator[None]:
    """Coordinate file and sidecar access across runner and viewer processes."""
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, operation)
        yield
    finally:
        os.close(descriptor)


def load_verified_demo_checkpoint(checkpoint_path: Path) -> Any:
    """Keep the verified generation pinned while loading trusted training state."""
    with _demo_checkpoint_lock(checkpoint_path.parent, operation=fcntl.LOCK_SH):
        verify_checkpoint_digest(checkpoint_path, required=True)
        return safe_torch_load(checkpoint_path, allow_unsafe_pickle=True)


def _preserve_checkpoint_access(destination: Path, staged: Path) -> None:
    """Require write access and preserve each replaced file's ownership and POSIX access ACL."""
    try:
        descriptor = os.open(destination, os.O_WRONLY)
    except FileNotFoundError:
        return
    try:
        source = os.fstat(descriptor)
        target = staged.stat()
        if (target.st_uid, target.st_gid) != (source.st_uid, source.st_gid):
            os.chown(staged, source.st_uid, source.st_gid)
        staged.chmod(stat.S_IMODE(source.st_mode))
        acl = "system.posix_acl_access"
        if acl in os.listxattr(descriptor):
            os.setxattr(staged, acl, os.getxattr(descriptor, acl))
        elif acl in os.listxattr(staged):
            # A newly staged inode may inherit an ACL that the destination never had.
            os.removexattr(staged, acl)
    finally:
        os.close(descriptor)


def publish_demo_checkpoint(checkpoint: dict[str, Any], checkpoint_path: Path) -> None:
    """Stage a complete file and digest before publishing the discoverable episode."""
    directory = checkpoint_path.parent
    with TemporaryDirectory(dir=directory, prefix=".checkpoint-") as staging:
        staged = Path(staging) / checkpoint_path.name
        torch.save(checkpoint, staged)
        persist_checkpoint_digest(staged)
        digest = _digest_path(checkpoint_path)
        previous = Path(staging) / "previous.sha256"
        # Serialize publishers of the pair without introducing a discoverable lock file.
        with _demo_checkpoint_lock(directory, operation=fcntl.LOCK_EX):
            staged_digest = _digest_path(staged)
            _preserve_checkpoint_access(checkpoint_path, staged)
            _preserve_checkpoint_access(digest, staged_digest)
            if digest.exists():
                previous.hardlink_to(digest)
            staged_digest.replace(digest)
            try:
                staged.replace(checkpoint_path)
            except OSError:
                if previous.exists():
                    previous.replace(digest)
                else:
                    digest.unlink()
                raise


def verify_checkpoint_digest(checkpoint_path: Path, *, required: bool = True) -> bool:
    """Verify the checkpoint SHA256 digest.

    A digest sidecar (``<checkpoint>.sha256``) is required by default. The
    ``required=False`` path remains only for explicit local-dev tooling and
    logs a loud warning when the digest is absent.

    LOW-06: The digest file is expected to contain a SHA256 hex digest with optional
    trailing newline. The strip() call removes any trailing whitespace (including
    newlines) to ensure robust comparison with the computed hash.
    """

    digest_path = _digest_path(checkpoint_path)
    if not digest_path.exists():
        if required:
            raise FileNotFoundError(
                f"Missing checksum file for {checkpoint_path}. Expected {digest_path}. "
                "Untrusted checkpoints must ship with a SHA256 digest. "
                "Regenerate the checkpoint with the current Townlet version, or pass required=False "
                "if this is an explicit local-dev path."
            )
        logger.warning("Missing checksum for checkpoint %s (expected %s); skipping verification.", checkpoint_path, digest_path)
        return False

    # LOW-06: strip() removes trailing whitespace (including newline added during write)
    expected = digest_path.read_text(encoding="utf-8").strip()
    actual = _compute_sha256(checkpoint_path)
    if actual != expected:
        raise ValueError(
            f"Checkpoint digest mismatch for {checkpoint_path}. Expected {expected} but computed {actual}. "
            "The file may be corrupted or tampered."
        )
    return True


def safe_torch_load(
    checkpoint_path: Path | str,
    *,
    map_location: torch.device | str | None = None,
    allow_unsafe_pickle: bool = False,
) -> Any:
    """Load a checkpoint under the PyTorch weights-only safety guard.

    By default this loads with ``weights_only=True``: pickled Python objects
    inside the checkpoint cannot execute arbitrary code, and only the
    allowlisted tensor / numpy types are deserialised. This is the only path
    that is safe for checkpoints whose origin is not fully trusted.

    Args:
        checkpoint_path: Path to checkpoint file.
        map_location: Device to map tensors to.
        allow_unsafe_pickle: Explicit opt-in for ``weights_only=False``.
            **Use only for trusted, locally-produced checkpoints** that
            embed custom Python objects (curriculum state, replay buffers,
            etc.). When True, ``torch.load`` will deserialise arbitrary
            pickle payloads, which is equivalent to executing whatever code
            is in the file. A loud WARN is logged for audit visibility.

    Raises:
        RuntimeError: If a checkpoint contains custom Python objects but
            ``allow_unsafe_pickle`` is False (the safe default).

    Note:
        PyTorch 2.6+ requires explicit allowlisting of numpy types when
        ``weights_only=True``. Those types are registered here.
    """
    if allow_unsafe_pickle:
        logger.warning(
            "Loading %s with allow_unsafe_pickle=True (weights_only=False). "
            "This deserialises arbitrary Python objects from the checkpoint and is "
            "ONLY safe for trusted, locally-produced files.",
            checkpoint_path,
        )
        return torch.load(checkpoint_path, map_location=map_location, weights_only=False)

    try:
        # PyTorch 2.6+ requires explicit allowlisting of numpy types
        # Register NumPy types required by PyTorch 2.6+ safe loading.

        import numpy as np

        safe_globals: list[Any] = [np.dtype]

        try:
            from numpy._core.multiarray import scalar as np_scalar_new

            safe_globals.append(np_scalar_new)
        except (ImportError, AttributeError):
            # Older numpy versions use numpy.core.multiarray instead
            try:
                from numpy.core.multiarray import scalar as np_scalar_old  # type: ignore[attr-defined]

                safe_globals.append(np_scalar_old)
            except (ImportError, AttributeError):
                pass  # If neither import works, proceed without it

        torch.serialization.add_safe_globals(safe_globals)

        return torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    except (pickle.UnpicklingError, ModuleNotFoundError, AttributeError) as exc:
        raise RuntimeError(
            f"Weights-only load failed for {checkpoint_path}: {type(exc).__name__}: {exc}. "
            "The checkpoint contains custom Python objects that cannot be safely deserialised. "
            "If this checkpoint is trusted and locally produced, pass allow_unsafe_pickle=True "
            "explicitly. Otherwise, regenerate it as a weights-only checkpoint."
        ) from exc
    except RuntimeError as exc:
        message = str(exc)
        if "weights_only" in message or "Weights only" in message:
            raise RuntimeError(
                f"Weights-only load failed for {checkpoint_path}: {message}. "
                "The checkpoint contains custom Python objects. "
                "If this checkpoint is trusted and locally produced, pass allow_unsafe_pickle=True "
                "explicitly. Otherwise, regenerate it as a weights-only checkpoint."
            ) from exc
        raise
