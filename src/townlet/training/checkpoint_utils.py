"""Helpers for checkpoint metadata and secure loading."""

from __future__ import annotations

import fcntl
import hashlib
import logging
import math
import os
import pickle
import shutil
import stat
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import cached_property
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, TypedDict

import torch

from townlet.config.effects_config import EFFECT_SEMANTICS_VERSION
from townlet.config.exploration_policy import EXPLORATION_RUNTIME_SCHEMA, ExplorationRuntime, PreparedExplorationRestore
from townlet.config.items_config import SPAWN_SEMANTICS_VERSION
from townlet.config.run_config import RecordingConfig, RunIdentityConfig
from townlet.config.world_roster import (
    WorldRosterDeclaration,
    canonical_bytes,
    validate_world_snapshot,
    world_binding,
    world_execution_identity,
)
from townlet.device import process_device
from townlet.effects.streams import COMMAND_DRAW_DOMAIN
from townlet.exploration.world_curiosity_state import WorldCuriosityDescriptor
from townlet.identity import identity
from townlet.training.accounting import validate_training_evidence
from townlet.training.candidate import CandidateState
from townlet.training.load_modes import (
    CHECKPOINT_GLOBS,
    CHECKPOINT_STAGING_PREFIX,
    MODE_GUARANTEES,
    CheckpointBoundary,
    CheckpointRef,
    LoadMode,
    SaveReason,
    check_run_id,
    checkpoint_path,
    digest_identity,
    filename_boundary,
    load_mode,
    publications,
    recording_root_locator,
    run_directory,
)
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.dto.token_spec import IdentityKey, degraded_lines
from townlet.universe.families import CheckpointField, Role, checkpoint_fields, resume_gate_hash
from townlet.vfs.random_draws import VFSRandomness, VFSWorldContext
from townlet.vfs.schema import agent_state_roster
from townlet.vfs.schema_hashes import EXPRESSION_SEMANTICS_VERSION

if TYPE_CHECKING:
    from townlet.config.world_roster import WorldAcceptedEpisode, WorldRecord
    from townlet.exploration.scoped_curiosity import CuriosityBank

_DIGEST_SUFFIX = ".sha256"
_DIGEST_BUFFER_SIZE = 1024 * 1024  # 1 MiB chunks keep memory bounded

# The single source of truth for the checkpoint payload format.
# Previously hardcoded as a magic `3` at two sites in demo/runner.py.
# 5: THE COMPACT TOKEN/REPLAY CUT. Every nested population and
# replay artifact now carries only the compact observation ABI and validates before
# any runtime state is applied. The immediately previous version describes a different ABI.
# 7: persistent-lifetime VFS registry state (`vfs_persistent_state`) is part of resume.
# 8: `effects_hash` (pack scope) and `items_appearance_hash` (level scope) are stamped and
#    compared (compiler re-review N5): effect dynamics and spawn rules were outside every gate.
# 9: the counter-based VFS draw state (`vfs_random_state`: run seed and episode counter) is
#    part of resume, so a resumed run draws exactly what the original drew.
# 10: the actual ENV boundary and outer Torch RNG state accompany native children.
# 11: source run, explicit access guarantees and authenticated publication boundary.
# 12: population 11 — no flat PER schedule key; sequential PER names its beta clock in episodes.
# 13: the runner persists its explicit declared-horizon verdict.
# 15: native curiosity BANK has no scope-conversion state.
# 31: meters are registry state; the agent state roster replaces the meter count.
# 32: a completion's agent-state reading is `final_state` (was `final_meters`).
# 33: no `bars` family hash; the gated family set derives from the registry.
# 34: the level's binding degradations (`degraded:` lines) are recorded, never compared.
# 35: the trained level is stamped as `level_name` (was `primary_level`); there is no primary level.
# 36: the 0.2.1 schema migration changes the level, Q head and token identities together.
# 37: groups in place of the former environment family.
# 38: command draws are scoped by event. The accepted VFS context restores their episode binding.
# 39: bind training work, launch limits and interruptions to the saved clocks and replay.
# 40: the expression semantics are recorded, so a refusal can name the ones that changed.
# 41: the position in the practice plan and the selected candidates with their weights. A save and its candidate cannot disagree.
# 42: each level stamps `movement_hash`, null without space, and resume compares it.
CHECKPOINT_FORMAT_VERSION = 42


class _NonFailureHorizonVerdict(TypedDict):
    status: Literal["pending", "passed", "exempt"]


class _FailedHorizonVerdict(TypedDict):
    status: Literal["failed"]
    diagnosis: str


DeclaredHorizonVerdict = _NonFailureHorizonVerdict | _FailedHorizonVerdict

# The complete DemoRunner artifact. Producers and both consumers share this one
# closed schema: only artifacts emitted by the current code are accepted.
_DEMO_RUNTIME_KEYS = frozenset(
    {
        "version",
        "run_id",
        "checkpoint_boundary",
        "load_guarantees",
        "episode",
        "timestamp",
        "population_state",
        "native_boundary",
        "curriculum_state",
        "vfs_persistent_state",
        "vfs_random_state",
        "command_draw_domain",
        "expression_semantics",
        "agent_ids",
        "epsilon",
        "completed_live_agent_steps",
        "declared_horizon_verdict",
        "practice_state",
        "candidate_state",
        "training_evidence",
        "transfer_report_digest",
        "run_identity",
        "sink_envelope",
        "level_name",
        "action_dim",
        "agent_state_names",
        "observation_schema_hash",
        "vfs_hash",
        "token_type_schema_hash",
        "layout_hash",
        "binding_degradations",
    }
)


def demo_checkpoint_keys() -> frozenset[str]:
    return _DEMO_RUNTIME_KEYS.union(field.key for level in (False, True) for field in checkpoint_fields(level))


DEMO_CHECKPOINT_KEYS = demo_checkpoint_keys()
PACK_HASH_KEYS = tuple(field.key for field in checkpoint_fields(False) if field.role is Role.GATES_RESUME)
LEVEL_HASH_KEYS = tuple((field.key, field.family.key) for field in checkpoint_fields(True) if field.role is Role.GATES_RESUME)

logger = logging.getLogger(__name__)


ScopedCuriosityLoadMode = Literal["initial", "live_episode", "completed_boundary"]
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
) -> CuriosityRestoreCandidate:
    """Prepare current runtime state in its receiver's native, single-use custody.

    The returned capability is installed by the same runtime under its existing
    authority rules.
    """
    if type(target_descriptor) is not ScopedCuriosityRestoreTarget or type(target_descriptor.runtime) is not ExplorationRuntime:
        raise ValueError("scoped restore requires a declared target and an actual exploration runtime")
    target = target_descriptor
    target.runtime.validate_restore_receiver(curiosity_owner=target.curiosity_owner)
    actual_descriptor = target.curiosity_owner.descriptor
    if type(target.descriptor) is not type(actual_descriptor) or target.descriptor != actual_descriptor:
        raise ValueError("scoped restore descriptor differs from the actual receiving BANK")
    if load_mode not in ("initial", "live_episode", "completed_boundary"):
        raise ValueError("scoped restore requires a current boundary mode")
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


def stamp_checkpoint_boundary(
    checkpoint: dict[str, Any],
    *,
    run_id: str,
    checkpoint_sequence: int,
    save_reason: SaveReason,
) -> None:
    """Bind owned native data to its source run and publication boundary."""
    _validate_checkpoint_format_version(checkpoint)
    check_run_id(run_id)
    if "run_id" in checkpoint and checkpoint["run_id"] != run_id:
        raise ValueError("cannot relabel the source checkpoint run")
    boundary = CheckpointBoundary.from_native(checkpoint, checkpoint_sequence=checkpoint_sequence, save_reason=save_reason)
    checkpoint.update(
        run_id=run_id,
        checkpoint_boundary=asdict(boundary),
        load_guarantees=dict(MODE_GUARANTEES),
    )


def _validate_checkpoint_format_version(checkpoint: Mapping[str, Any]) -> None:
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Demo checkpoint payload must be a mapping; got {type(checkpoint).__name__}.")
    version = checkpoint.get("version")
    if type(version) is not int or version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint version: {version}\nExpected version {CHECKPOINT_FORMAT_VERSION}. "
            "The current format requires event-scoped command draws and consumer-snapshot VFS expressions. "
            f"Recorded expression semantics: {checkpoint.get('expression_semantics')!r}. Expected {EXPRESSION_SEMANTICS_VERSION!r}, "
            "in which each `parallel` branch reads the values its group was entered with and an effect hook reads "
            "`elapsed_ticks` and `duration_remaining` as exact ints, and `agent_id` is a reference and not a number. "
            f"Item appearance rules now follow {SPAWN_SEMANTICS_VERSION!r}: a refused periodic replacement waits a whole period "
            "and one random replacement tries one position. "
            f"Effects now follow {EFFECT_SEMANTICS_VERSION!r}: within each scope a world's effects tick oldest first. "
            "Use the matching version to inspect the original run. Please retrain from scratch."
        )


def _validate_command_domain(checkpoint: Mapping[str, Any]) -> None:
    domain = checkpoint.get("command_draw_domain")
    if type(domain) is not str or domain != COMMAND_DRAW_DOMAIN:
        raise ValueError(f"Checkpoint command_draw_domain {domain!r} is incompatible. Expected {COMMAND_DRAW_DOMAIN!r}.")


def _validate_expression_semantics(checkpoint: Mapping[str, Any]) -> None:
    recorded = checkpoint.get("expression_semantics")
    if type(recorded) is not str or recorded != EXPRESSION_SEMANTICS_VERSION:
        raise ValueError(
            f"Checkpoint expression semantics {recorded!r} are incompatible. Expected {EXPRESSION_SEMANTICS_VERSION!r}. "
            "The same declarations now evaluate differently: an effect hook reads `elapsed_ticks` and `duration_remaining` as exact ints, "
            "`agent_id` is a reference and not a number, "
            "and each `parallel` branch reads the values its group was entered with. Continue this run with the release that wrote it."
        )


def validate_demo_checkpoint_payload(checkpoint: Mapping[str, Any]) -> None:
    """Validate the exact current outer DemoRunner checkpoint schema."""
    _validate_checkpoint_format_version(checkpoint)

    checkpoint_keys = set(checkpoint)
    required_keys = demo_checkpoint_keys()
    if checkpoint_keys != required_keys:
        missing = sorted(required_keys - checkpoint_keys)
        unknown = sorted(checkpoint_keys - required_keys)
        raise ValueError(
            "Demo checkpoint key set mismatch: "
            f"missing={missing}, unknown={unknown}. "
            "This checkpoint payload is no longer supported; retrain from scratch."
        )

    _validate_command_domain(checkpoint)
    _validate_expression_semantics(checkpoint)
    check_run_id(checkpoint["run_id"])
    if checkpoint["transfer_report_digest"] is not None:
        digest_identity(checkpoint["transfer_report_digest"], "transfer report digest")
    if type(checkpoint["run_identity"]) is not dict:
        raise ValueError("checkpoint run_identity must be a serialized record")
    run_identity = RunIdentityConfig.model_validate(checkpoint["run_identity"], strict=True)
    if checkpoint["run_hash"] != identity(run_identity):
        raise ValueError("checkpoint run identity disagrees with run_hash")
    sinks = checkpoint["sink_envelope"]
    if type(sinks) is not dict or sinks.keys() != {"recording", "output_subdir", "recording_root"}:
        raise ValueError("checkpoint sink_envelope requires recording, output_subdir and recording_root")
    output_subdir = sinks["output_subdir"]
    if type(output_subdir) is not str or not output_subdir or output_subdir != output_subdir.strip():
        raise ValueError("checkpoint sink_envelope.output_subdir must be a nonempty trimmed string")
    recording = sinks["recording"]
    if recording is not None:
        RecordingConfig.model_validate(recording, strict=True).validate_lane(run_identity.worlds)
        recording_root_locator(sinks["recording_root"], context="checkpoint sink_envelope.recording_root")
    elif sinks["recording_root"] is not None:
        raise ValueError("checkpoint sink_envelope.recording_root requires a recording declaration")
    degradations = checkpoint["binding_degradations"]
    if type(degradations) is not list or any(type(line) is not str or not line.startswith("degraded: ") for line in degradations):
        raise ValueError("Demo checkpoint binding_degradations must be a list of `degraded:` lines.")
    verdict = checkpoint["declared_horizon_verdict"]
    if (
        type(verdict) is not dict
        or type(verdict.get("status")) is not str
        or verdict["status"] not in ("pending", "passed", "failed", "exempt")
    ):
        raise ValueError("Demo checkpoint declared_horizon_verdict must have status pending, passed, failed, or exempt.")
    if verdict["status"] == "failed":
        if verdict.keys() != {"status", "diagnosis"} or type(verdict["diagnosis"]) is not str or not verdict["diagnosis"].strip():
            raise ValueError("Demo checkpoint declared_horizon_verdict with status failed requires a nonempty diagnosis.")
    elif verdict.keys() != {"status"}:
        raise ValueError("Demo checkpoint declared_horizon_verdict only allows a diagnosis with status failed.")
    if (checkpoint["practice_state"] is None) != (checkpoint["practice_hash"] is None):
        raise ValueError("Demo checkpoint practice_state must be present exactly when the level declares practice")
    boundary = CheckpointBoundary.validate(checkpoint)
    world = checkpoint["native_boundary"]["world_state"]
    digest_identity(world.get("execution_identity"), "native world execution identity")
    if checkpoint["load_guarantees"] != dict(MODE_GUARANTEES) or boundary.mode != "learned_fresh_episode":
        raise ValueError("checkpoint does not declare current mode guarantees")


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
    """Correlate runner progress, epsilon, and the horizon verdict with the saved learner."""
    population = checkpoint["population_state"]
    ledger = population["clock_ledger"]
    completed = ledger["completed_batch_episodes"]
    if (
        checkpoint["episode"] != completed
        or checkpoint["completed_live_agent_steps"] != ledger["eligible_transitions"]
        or checkpoint["epsilon"] != population["exploration_state"]["selector"]["epsilon"]
    ):
        raise ValueError("Runner continuation fields disagree with the actual native population state")
    try:
        declared = checkpoint["run_identity"]["episodes"]
    except (KeyError, TypeError) as error:
        raise ValueError("Demo checkpoint declared_horizon_verdict requires saved run.identity.episodes.") from error
    if type(declared) is not int or declared <= 0:
        raise ValueError("Demo checkpoint declared_horizon_verdict requires a positive integer run.identity.episodes.")

    status = checkpoint["declared_horizon_verdict"]["status"]
    if (status == "pending") != (completed < declared):
        raise ValueError(
            f"Demo checkpoint declared_horizon_verdict status {status!r} disagrees with {completed} of {declared} episodes completed."
        )
    updates = ledger["optimizer_updates"]
    if type(updates) is not int or updates < 0:
        raise ValueError("Demo checkpoint declared_horizon_verdict requires a nonnegative integer optimizer_updates clock.")
    if status == "failed" and updates != 0:
        raise ValueError("Demo checkpoint declared_horizon_verdict with status failed requires zero optimizer updates.")
    if status == "passed" and updates < 1:
        raise ValueError("Demo checkpoint declared_horizon_verdict with status passed requires at least one optimizer update.")
    CandidateState.from_state(checkpoint["candidate_state"], completed_batches=completed, optimizer_updates=updates)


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
    num_agents: int,
) -> None:
    """Validate exact outer fields bound to the initialized runtime."""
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


def attach_binding_degradations(checkpoint: dict[str, Any], level: CompiledUniverse.LevelMetadata) -> None:
    """Record what the level's brain cannot bind, as its ``degraded:`` lines (``[]`` when none).

    A record for whoever reads the checkpoint, not an identity field: nothing compares it, and a
    resume recomputes the lines from the compiled level. That is why it is not stamped by
    `attach_universe_metadata`, which stamps only what `assert_checkpoint_identity` compares."""
    checkpoint["binding_degradations"] = list(degraded_lines(level.binding_degradations))


def attach_universe_metadata(checkpoint: dict[str, Any], universe: CompiledUniverse, level_name: str) -> None:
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

    level = universe.get_level(level_name)

    # The level the checkpoint was trained at; compared on resume by assert_checkpoint_identity.
    checkpoint["level_name"] = level_name
    checkpoint["action_dim"] = level.action_metadata.total_actions
    checkpoint["agent_state_names"] = list(agent_state_roster(level.vfs_variables))
    checkpoint["observation_schema_hash"] = level.observation_schema_hash
    checkpoint["vfs_hash"] = level.vfs_hash
    checkpoint["command_draw_domain"] = COMMAND_DRAW_DOMAIN
    checkpoint["expression_semantics"] = EXPRESSION_SEMANTICS_VERSION
    # The two TokenSpec hashes ARE the observation identity since the unit-3 cut.
    # `token_type_schema_hash` is the token-net transfer contract (payload-schema
    # contents, spatial coordinate width, VALUE_BLOCK_WIDTH via the feature names);
    # `layout_hash` is the flat-net contract (capacities, slot bindings, total_dims).
    checkpoint["token_type_schema_hash"] = level.token_type_schema_hash
    checkpoint["layout_hash"] = level.layout_hash
    for is_level in (False, True):
        for field in checkpoint_fields(is_level):
            checkpoint[field.key] = _family_digest(universe, level_name, field)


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


def assert_checkpoint_token_type_schema_hash(checkpoint: Mapping[str, Any], universe: CompiledUniverse, level_name: str) -> None:
    """The TOKEN-NET checkpoint gate: compare the TokenSpec
    type-schema hash — payload-schema CONTENTS (closed-vocabulary members,
    spatial coordinate width, VALUE_BLOCK_WIDTH, spelled out through the feature names) —
    so an engine vocabulary bump produces this banner, not a shape error deep in
    ``load_state_dict``. Deliberately NOT the layout hash: capacities and slot
    bindings are entity variation, which a token net absorbs by design.

    Used by token nets (``brain.encoder.type='token_set'``).
    """
    level = universe.get_level(level_name)
    checkpoint_hash = checkpoint.get("token_type_schema_hash")
    if checkpoint_hash is None:
        raise ValueError("Checkpoint missing token_type_schema_hash; regenerate the checkpoint with the latest compiler.")
    if checkpoint_hash != level.token_type_schema_hash:
        raise ValueError(
            f"Checkpoint token_type_schema_hash mismatch: checkpoint={str(checkpoint_hash)[:16]}..., "
            f"current={level.token_type_schema_hash[:16]}... "
            "The engine's token payload schemas have changed since the checkpoint was created "
            "(a closed-vocabulary member, spatial coordinate width, or VALUE_BLOCK_WIDTH moved). "
            "Per-type encoder weights are not exchangeable across this boundary; retrain."
        )


def assert_checkpoint_layout_hash(checkpoint: Mapping[str, Any], universe: CompiledUniverse, level_name: str) -> None:
    """The FLAT-NET checkpoint gate capability: compare the
    TokenSpec serialization-layout hash — type order, capacities, slot-binding
    identity, ``total_dims``. A flat reader's dims are positional, so a re-bound
    slot changes what a dim MEANS even at equal width; this hash is the contract
    that catches it. Since the unit-3 cut this is THE flat-reader observation gate:
    the obs-dim and field-uuid legs retired with their producer.
    """
    level = universe.get_level(level_name)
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
    level_name: str,
) -> None:
    """Raise ValueError when checkpoint observation/action dims mismatch universe.

    The compiled encoder selects the observation gate:

    - ``"token_set"``: the TokenSpec TYPE-SCHEMA hash —
      the token-native transfer contract.
      Capacities and slot bindings are entity variation a token net absorbs by design,
      so they are deliberately excluded.
    - ``"flat_mlp"``: the LAYOUT hash — type order,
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

    level = universe.get_level(level_name)

    action_dim = checkpoint.get("action_dim")
    if action_dim is not None and action_dim != level.action_metadata.total_actions:
        raise ValueError(f"Checkpoint action_dim mismatch: checkpoint={action_dim}, current={level.action_metadata.total_actions}")

    if level.brain.encoder.type == "token_set":
        assert_checkpoint_token_type_schema_hash(checkpoint, universe, level_name)
    else:
        assert_checkpoint_layout_hash(checkpoint, universe, level_name)

    _require_family_matches(checkpoint, universe, level_name, level=True, roles={Role.GATES_RESUME, Role.GATES_TRANSFER})


def _family_digest(universe: CompiledUniverse, level_name: str, field: CheckpointField) -> str | None:
    if field.stored_at_level:
        return universe.family_hashes_for_level(level_name)[field.key]
    return universe.family_hashes[field.key]


def _require_family_matches(
    checkpoint: Mapping[str, Any], universe: CompiledUniverse, level_name: str, *, level: bool, roles: set[Role]
) -> None:
    for field in checkpoint_fields(level):
        if field.role not in roles:
            continue
        current = _family_digest(universe, level_name, field)
        if current is None and not field.nullable:
            raise ValueError(f"Universe missing {field.key}; recompile the config pack.")
        family_name = field.family.key
        description = f"The {family_name} configuration" if level else f"The pack-scope {family_name} declaration"
        if field.family.semantics is not None:
            description += f" or how it runs (now {field.family.semantics!r})"
        _require_hash_match(checkpoint, field.key, current, description)


def assert_checkpoint_pack_hashes(checkpoint: Mapping[str, Any], universe: CompiledUniverse, level_name: str) -> None:
    """Compare every registered pack family that participates in resume."""
    _require_family_matches(checkpoint, universe, level_name, level=False, roles={Role.GATES_RESUME, Role.GATES_TRANSFER})


def assert_checkpoint_transfer_families(checkpoint: Mapping[str, Any], universe: CompiledUniverse, level_name: str) -> None:
    """Compare any authored families that also bind a deliberate weight transfer."""
    for is_level in (False, True):
        _require_family_matches(checkpoint, universe, level_name, level=is_level, roles={Role.GATES_TRANSFER})


def surface_brain_lineage(checkpoint: Mapping[str, Any]) -> None:
    """Report a brain-lineage fork before the checkpoint is used.

    Legibility, not validation: assert_checkpoint_dimensions still enforces effective
    brain_hash equality for resume. This makes the fork visible to a human loading an
    artifact whose brain diverges from its pack baseline.

    The stamp must be present. A null value means every level declares its own brain.
    """
    if "pack_brain_hash" not in checkpoint:
        raise ValueError("Checkpoint missing pack_brain_hash; regenerate the checkpoint with the latest compiler.")
    pack_hash = checkpoint["pack_brain_hash"]
    effective_hash = checkpoint.get("brain_hash")
    if pack_hash is not None and pack_hash != effective_hash:
        logger.warning(
            "brain lineage fork: this checkpoint's effective brain (%s...) diverges from its "
            "pack baseline (%s...) at level %s — a per-level brain.yaml override. It is NOT "
            "interchangeable with unforked artifacts of the same pack.",
            str(effective_hash)[:16],
            str(pack_hash)[:16],
            checkpoint["level_name"],
        )


def assert_checkpoint_vfs_hash(checkpoint: Mapping[str, Any], universe: CompiledUniverse, level_name: str) -> bool:
    """Require the selected checkpoint to have the current VFS identity."""
    if universe is None:
        raise ValueError("universe parameter cannot be None - compiled universe required for VFS hash validation")

    level = universe.get_level(level_name)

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
    raise ValueError(message)


def follow_checkpoint_seed(checkpoint: Mapping[str, Any], universe: CompiledUniverse, level_name: str) -> CompiledUniverse:
    """Read the pack's level on the run seed a verified checkpoint records.

    A tool that holds a checkpoint follows the checkpoint's seed, not the pack's declared one: a
    launch that overrides the seed to S is the run of a pack that declares S, so the declared
    seed says nothing about the checkpoint. Every run takes this path; a run on the declared
    seed gets the declared level back.

    Call this only with a checkpoint, or its projection, that ``_validate_source`` accepted.
    That check binds ``run_identity.seed`` to ``run_hash``, to the native world's
    ``training_seed`` and to its execution identity. The identity gates still compare
    everything else with the pack, the run's worlds and episodes included, because the view
    keeps the pack's values for them.
    """
    seed = checkpoint["run_identity"]["seed"]
    declared = universe.get_level(level_name).run.identity.seed
    if seed != declared:
        logger.warning(
            "Run seed %d, from the checkpoint; the pack declares %d. Level '%s' is read on the checkpoint's seed.",
            seed,
            declared,
            level_name,
        )
    return universe.with_run_seed(level_name, seed)


def recorded_seed_refusal(checkpoint: Mapping[str, Any], *, selected: int, declared: int, overridden: bool) -> str | None:
    """Explain a launch that was told another seed than the checkpoint's run trained on.

    A launch that starts before it holds a checkpoint is told its seed and each checkpoint
    verifies it. Returns None when they agree, otherwise the finding and what to select instead.
    """
    recorded = checkpoint["run_identity"]["seed"]
    if recorded == selected:
        return None
    if overridden:
        source = f"an explicit override of the declared seed {declared}"
    else:
        source = "declared, with no override"
    if recorded == declared:
        remedy = "Omit the seed override"
    else:
        remedy = f"Select seed {recorded} (select_run_seed, or --run-seed {recorded})"
    return f"this run trained on seed {recorded}, but this launch selects seed {selected} ({source}), so its run_hash differs. {remedy}"


def assert_checkpoint_identity(checkpoint: Mapping[str, Any], universe: CompiledUniverse, level_name: str) -> bool:
    """The single identity gate every checkpoint consumer routes through.

    Both DemoRunner (training resume) and
    LiveInferenceServer (the serving path) call this, so a check added here is
    enforced on both paths at once. Do not hand-roll this chain at a call site.

    Checks the format, reports brain lineage, and compares VFS, action and
    observation products plus registered resume family hashes and the selected
    level. The transport fingerprint is deliberately not part of identity.

    Returns True when the checkpoint may be resumed. Every mismatch raises ValueError.
    """
    _validate_checkpoint_format_version(checkpoint)
    _validate_command_domain(checkpoint)
    _validate_expression_semantics(checkpoint)
    if universe is None:
        raise ValueError("universe parameter cannot be None - compiled universe required for identity validation")

    # The level is checked first: every later gate compares against that level's products,
    # and the lineage report names it.
    checkpoint_level = checkpoint.get("level_name")
    if checkpoint_level is None:
        raise ValueError("Checkpoint missing level_name; regenerate the checkpoint.")
    if checkpoint_level != level_name:
        raise ValueError(
            f"Checkpoint level mismatch: checkpoint={checkpoint_level}, selected={level_name}. "
            "A checkpoint trained at one level does not resume into another level of the same pack."
        )

    # Report a lineage fork before comparing hashes, but only after validating the
    # format. An unsupported format need not carry the lineage stamp.
    surface_brain_lineage(checkpoint)

    assert_checkpoint_vfs_hash(checkpoint, universe, level_name)

    assert_checkpoint_dimensions(checkpoint, universe, level_name)
    assert_checkpoint_pack_hashes(checkpoint, universe, level_name)

    return True


@dataclass(frozen=True)
class TokenRosterReport:
    """Sorted type and parameter dispositions for a cross-universe weight load.

    A shape mismatch outside the per-type encoders drops the source tensor and
    cold-starts the target parameter of the same name. Missing parameters are the
    subset of cold-starts whose names are absent from the source.

    Learned slot tables (``encoder.slot_embeddings.<type>``) are carried row by identity key. A
    table whose keys equal the source's, row for row, is copied whole and is a loaded parameter
    like any other: every loaded parameter is bitwise the source tensor of its name.
    ``keyed_parameters`` are the other target tables, written whole: each target key's row is the
    source row of the same key; a row the source lacks keeps the target's value. Per type, ``*_keys`` name
    the keys carried, cold (target only) and dropped (source only); ``*_traits`` do the same for
    trait vectors, which are carried by name. A type with any cold or dropped key or trait is
    partial.
    """

    loaded_types: tuple[str, ...]
    cold_started_types: tuple[str, ...]
    dropped_types: tuple[str, ...]
    cold_started_modules: tuple[str, ...]
    partial_types: tuple[str, ...]
    loaded_parameters: tuple[str, ...]
    missing_parameters: tuple[str, ...]
    cold_started_parameters: tuple[str, ...]
    dropped_parameters: tuple[str, ...]
    keyed_parameters: tuple[str, ...]
    carried_keys: Mapping[str, tuple[str, ...]]
    cold_keys: Mapping[str, tuple[str, ...]]
    dropped_keys: Mapping[str, tuple[str, ...]]
    carried_traits: Mapping[str, tuple[str, ...]]
    cold_traits: Mapping[str, tuple[str, ...]]
    dropped_traits: Mapping[str, tuple[str, ...]]

    @property
    def is_clean(self) -> bool:
        # A trait's vector is a parameter named by the trait, so an unequal trait set is already a
        # cold-started or dropped parameter. A slot table carried by key is one parameter whose
        # rows may still be cold or dropped.
        return not (
            self.cold_started_parameters or self.dropped_parameters or any(self.cold_keys.values()) or any(self.dropped_keys.values())
        )

    @property
    def identity_line(self) -> str:
        """What the load matched by name between the two packs, and what it could not carry."""

        def listed(per_type: Mapping[str, tuple[str, ...]]) -> str:
            names = sorted({name for names in per_type.values() for name in names})
            if not names:
                return "none"
            return ", ".join(names)

        return (
            f"Carried by id: {listed(self.carried_keys)}. Cold: {listed(self.cold_keys)}. "
            f"Dropped: {listed(self.dropped_keys)}. Traits carried: {listed(self.carried_traits)}. "
            f"Cold: {listed(self.cold_traits)}. Dropped: {listed(self.dropped_traits)}. "
            "This matches ids and names only, not what each pack declares under them."
        )


@dataclass(frozen=True)
class _TransferStorageRegion:
    name: str
    device: torch.device
    start: int
    end: int
    element_bytes: int
    stride_divisor: int
    dimensions: tuple[tuple[int, int], ...]
    dense: bool
    will_write: bool

    @cached_property
    def element_starts(self) -> list[int]:
        starts = [self.start]
        for size, step in self.dimensions:
            starts = [start + index * step for index in range(size) for start in starts]
        starts.sort()
        return starts

    def intervals(self) -> Iterator[tuple[int, int]]:
        if self.dense:
            yield self.start, self.end
        else:
            for start in self.element_starts:
                yield start, start + self.element_bytes

    def overlaps(self, other: _TransferStorageRegion) -> bool:
        if self.device != other.device or self.start >= other.end or other.start >= self.end:
            return False

        # Element starts occupy one residue class modulo the common stride
        # divisor. Byte positions between element starts can still be shared,
        # so account for both element widths before proving disjointness.
        period = math.gcd(self.stride_divisor, other.stride_divisor)
        if period:
            offset = (other.start - self.start) % period
            if offset >= self.element_bytes and offset + other.element_bytes <= period:
                return False

        # Intersect the actual byte intervals when the inexpensive tests
        # cannot decide. A dense tensor contributes its entire span at once.
        left, right = self.intervals(), other.intervals()
        first, second = next(left, None), next(right, None)
        while first is not None and second is not None:
            if first[1] <= second[0]:
                first = next(left, None)
            elif second[1] <= first[0]:
                second = next(right, None)
            else:
                return True
        return False


def _validate_token_transfer_destinations(
    parameters: Mapping[str, torch.Tensor],
    buffers: Iterator[tuple[str, torch.Tensor]],
    loaded: set[str],
) -> None:
    """Prove destination writes stay within distinct, writable tensor regions."""
    if not loaded:
        return

    regions: list[_TransferStorageRegion] = []
    for name, tensor in (*parameters.items(), *buffers):
        writable = name in loaded
        if writable and type(tensor) is not torch.nn.Parameter:
            raise ValueError(f"Token transfer destination {name!r} uses an unsupported parameter type")
        if writable and tensor.is_inference() and not torch.is_inference_mode_enabled():
            raise ValueError(f"Token transfer destination {name!r} is an inference tensor outside inference mode")
        if tensor.layout != torch.strided or tensor.is_meta:
            raise ValueError(f"Token transfer cannot verify the storage layout of target tensor {name!r}")
        if tensor.numel() == 0:
            continue

        # Sorted strides often prove each step clears every smaller-stride
        # dimension's extent. Only enumerate addresses when this proof fails.
        extent = 1
        stride_divisor = 0
        dense = True
        needs_internal_check = False
        dimensions: list[tuple[int, int]] = []
        element_bytes = tensor.element_size()
        for stride, size in sorted(zip(tensor.stride(), tensor.shape, strict=True)):
            if size <= 1:
                continue
            if stride == 0:
                if writable:
                    raise ValueError(f"Token transfer destination {name!r} has overlapping strides")
                continue  # Repeated reads of the same storage need only one range.
            needs_internal_check |= stride < extent
            dense &= stride == extent
            extent += stride * (size - 1)
            stride_divisor = math.gcd(stride_divisor, stride)
            dimensions.append((size, stride * element_bytes))

        start = tensor.data_ptr()
        if start == 0:
            raise ValueError(f"Token transfer cannot address target tensor {name!r}")
        region = _TransferStorageRegion(
            name=name,
            device=tensor.device,
            start=start,
            end=start + extent * element_bytes,
            element_bytes=element_bytes,
            stride_divisor=stride_divisor * element_bytes,
            dimensions=tuple(dimensions),
            dense=dense,
            will_write=writable,
        )
        if writable and needs_internal_check and any(a == b for a, b in pairwise(region.element_starts)):
            raise ValueError(f"Token transfer destination {name!r} has overlapping strides")
        regions.append(region)

    for index, region in enumerate(regions):
        for other in regions[index + 1 :]:
            if (region.will_write or other.will_write) and region.overlaps(other):
                raise ValueError(f"Token transfer target tensors {region.name!r} and {other.name!r} have overlapping storage")


_TOKEN_ENCODER_PARAMETER_PREFIX = "encoder.encoders."
#: ``slot_identity: learned`` tables, one row per identity key of the type: carried row by key.
_TOKEN_SLOT_EMBEDDING_PREFIX = "encoder.slot_embeddings."
#: Trait vectors, ``encoder.trait_embeddings.<type>.trait_<name>``: carried by exact name.
_TOKEN_TRAIT_PREFIX = "encoder.trait_embeddings."
_TRAIT_NAME_PREFIX = "trait_"


@dataclass(frozen=True)
class TokenIdentities:
    """What one side of a transfer's tables and trait vectors stand for: per tabled type, its
    table rows' identity keys in row order; per type, the trait names it has a vector for."""

    keys: Mapping[str, Sequence[IdentityKey]]
    traits: Mapping[str, Sequence[str]]


def load_token_network_state_by_type(
    network: torch.nn.Module,
    source_state: Mapping[str, torch.Tensor],
) -> TokenRosterReport:
    """Partially transfer raw weights only when the source has per-type encoder parameters.

    A raw state dict carries no identity keys, so its slot tables are never carried (equal shapes
    can hide different bindings): each is reported dropped and the target's cold. Trait vectors
    carry by exact name, which is their key."""
    if not any(key.startswith(_TOKEN_ENCODER_PARAMETER_PREFIX) for key in source_state):
        raise ValueError(
            "Token transfer requires a token_set source encoder, but the source state has no per-type encoder parameters "
            "(flat_mlp or incomplete state)."
        )
    return _load_token_network_state(network, source_state, parameter_policy="partial", identities=None)


def load_token_network_state_by_type_with_policy(
    network: torch.nn.Module,
    source_state: Mapping[str, torch.Tensor],
    *,
    parameter_policy: Literal["partial", "strict_complete"],
    source_keys: Mapping[str, Sequence[IdentityKey]],
    target_keys: Mapping[str, Sequence[IdentityKey]],
    source_traits: Mapping[str, Sequence[str]],
    target_traits: Mapping[str, Sequence[str]],
) -> TokenRosterReport:
    """Load learned parameters by token type, identity key and exact state key.

    Partial transfer loads matching parameters and reports all omitted or discarded keys. Strict
    transfer requires a complete bidirectional match: every parameter, every table key and every
    trait on both sides, in any order. A learned slot table is written whole: each target key's
    row is the source row of the same key; a row the source lacks keeps the target's value. Trait vectors carry
    by name. Both policies refuse shape mismatches on shared types before writing any target
    parameter. Target-owned buffers are never written. Destination strides and storage must
    establish that the writes cannot overlap any other target tensor.
    """
    identities = (TokenIdentities(source_keys, source_traits), TokenIdentities(target_keys, target_traits))
    return _load_token_network_state(network, source_state, parameter_policy=parameter_policy, identities=identities)


def _names(per_type: Mapping[str, tuple[str, ...]], type_name: str) -> list[str]:
    """One type's names from a report's per-type mapping; a type it does not list has none."""
    if type_name in per_type:
        return list(per_type[type_name])
    return []


def _trait_parameter(type_name: str, trait: str) -> str:
    return f"{_TOKEN_TRAIT_PREFIX}{type_name}.{_TRAIT_NAME_PREFIX}{trait}"


def _traits_in(keys: set[str]) -> dict[str, set[str]]:
    """Per type, the trait names a state's parameter names hold a vector for."""
    found: dict[str, set[str]] = {}
    for key in keys:
        if key.startswith(_TOKEN_TRAIT_PREFIX):
            type_name, parameter = key[len(_TOKEN_TRAIT_PREFIX) :].split(".", 1)
            if type_name not in found:
                found[type_name] = set()
            found[type_name].add(parameter.removeprefix(_TRAIT_NAME_PREFIX))
    return found


def _require_traits(side: str, declared: Mapping[str, Sequence[str]], held: dict[str, set[str]]) -> None:
    named = {type_name: set(names) for type_name, names in declared.items() if names}
    if named != held:
        raise ValueError(
            f"Token transfer {side} trait vectors {sorted(held.items())} disagree with its compiled traits {sorted(named.items())}"
        )


def _load_token_network_state(
    network: torch.nn.Module,
    source_state: Mapping[str, torch.Tensor],
    *,
    parameter_policy: Literal["partial", "strict_complete"],
    identities: tuple[TokenIdentities, TokenIdentities] | None,
) -> TokenRosterReport:
    from townlet.agent.networks import QNetwork, TokenSetEncoder

    if not isinstance(network, QNetwork) or not isinstance(network.encoder, TokenSetEncoder):
        raise ValueError(f"load_token_network_state_by_type requires a token-native Q-network, got {type(network).__name__}")
    if parameter_policy not in ("partial", "strict_complete"):
        raise ValueError(f"Unknown token transfer parameter policy: {parameter_policy!r}")

    def _type_of(key: str) -> str | None:
        for prefix in (_TOKEN_ENCODER_PARAMETER_PREFIX, "encoder.type_embeddings.", _TOKEN_SLOT_EMBEDDING_PREFIX, _TOKEN_TRAIT_PREFIX):
            if key.startswith(prefix):
                return key[len(prefix) :].split(".", 1)[0]
        return None

    target_parameters = dict(network.named_parameters(remove_duplicate=False))
    target_types = set(network.token_type_names)
    source_types = {type_name for key in source_state if (type_name := _type_of(key)) is not None}
    shared_types = target_types & source_types
    source_keys = set(source_state)
    target_keys = set(target_parameters)
    loaded: set[str] = set()
    keyed: dict[str, torch.Tensor] = {}
    carried_keys: dict[str, tuple[str, ...]] = {}
    cold_keys: dict[str, tuple[str, ...]] = {}
    dropped_keys: dict[str, tuple[str, ...]] = {}

    source_trait_names, target_trait_names = _traits_in(source_keys), _traits_in(target_keys)
    if identities is not None:
        _require_traits("source", identities[0].traits, source_trait_names)
        _require_traits("target", identities[1].traits, target_trait_names)

    for key in sorted(source_keys & target_keys):
        if key.startswith(_TOKEN_SLOT_EMBEDDING_PREFIX):
            continue
        source_tensor = source_state[key]
        target_tensor = target_parameters[key]
        if source_tensor.shape == target_tensor.shape:
            loaded.add(key)
            continue
        key_type = _type_of(key)
        if key_type is not None:
            raise ValueError(
                f"Token payload-schema mismatch on shared type {key_type!r}: parameter {key!r} is "
                f"{tuple(source_tensor.shape)} in the checkpoint but {tuple(target_tensor.shape)} in the current network."
            )

    if identities is not None:
        source_ids, target_ids = identities
        for key in sorted((source_keys | target_keys) - loaded):
            if not key.startswith(_TOKEN_SLOT_EMBEDDING_PREFIX):
                continue
            type_name = key[len(_TOKEN_SLOT_EMBEDDING_PREFIX) :]
            source_rows: tuple[IdentityKey, ...] = ()
            if key in source_keys:
                if type_name not in source_ids.keys:
                    raise ValueError(f"Token transfer source table {key!r} has no identity keys")
                source_rows = tuple(source_ids.keys[type_name])
                if source_state[key].shape[0] != len(source_rows):
                    raise ValueError(
                        f"Token transfer source table {key!r} has {source_state[key].shape[0]} rows for {len(source_rows)} keys"
                    )
            if key not in target_keys:
                # The target has no table for the type: the source table is a dropped parameter.
                dropped_keys[type_name] = tuple(sorted(row.label for row in source_rows))
                continue
            if type_name not in target_ids.keys:
                raise ValueError(f"Token transfer target table {key!r} has no identity keys")
            target_rows = tuple(target_ids.keys[type_name])
            target_tensor = target_parameters[key]
            if target_tensor.shape[0] != len(target_rows):
                raise ValueError(f"Token transfer target table {key!r} has {target_tensor.shape[0]} rows for {len(target_rows)} keys")
            if key not in source_keys:
                # The source has no table for the type: the target table is a cold-started parameter.
                cold_keys[type_name] = tuple(sorted(row.label for row in target_rows))
                continue
            if source_state[key].shape[1:] != target_tensor.shape[1:]:
                raise ValueError(
                    f"Token payload-schema mismatch on shared type {type_name!r}: table {key!r} rows are "
                    f"{tuple(source_state[key].shape[1:])} in the checkpoint but {tuple(target_tensor.shape[1:])} in the current network."
                )
            if target_rows == source_rows:
                # The same keys in the same rows: the table is the source's, copied whole.
                loaded.add(key)
                carried_keys[type_name] = tuple(sorted(row.label for row in target_rows))
                cold_keys[type_name] = dropped_keys[type_name] = ()
                continue
            # A row not carried keeps the target's value, as a table or module not carried does.
            table = target_tensor.detach().clone()
            index = {row: position for position, row in enumerate(source_rows)}
            with torch.no_grad():
                for position, row in enumerate(target_rows):
                    if row in index:
                        table[position].copy_(source_state[key][index[row]])
            keyed[key] = table
            carried_keys[type_name] = tuple(sorted(row.label for row in target_rows if row in index))
            cold_keys[type_name] = tuple(sorted(row.label for row in target_rows if row not in index))
            dropped_keys[type_name] = tuple(sorted(row.label for row in source_rows if row not in set(target_rows)))

    carried_traits: dict[str, tuple[str, ...]] = {}
    cold_traits: dict[str, tuple[str, ...]] = {}
    dropped_traits: dict[str, tuple[str, ...]] = {}
    for type_name in sorted(set(source_trait_names) | set(target_trait_names)):
        held: set[str] = set()
        wanted: set[str] = set()
        if type_name in source_trait_names:
            held = source_trait_names[type_name]
        if type_name in target_trait_names:
            wanted = target_trait_names[type_name]
        carried_traits[type_name] = tuple(sorted(name for name in wanted & held if _trait_parameter(type_name, name) in loaded))
        cold_traits[type_name] = tuple(sorted(name for name in wanted if _trait_parameter(type_name, name) not in loaded))
        dropped_traits[type_name] = tuple(sorted(name for name in held if _trait_parameter(type_name, name) not in loaded))

    cold_started = target_keys - loaded - set(keyed)
    dropped = source_keys - loaded - set(keyed)
    unequal = {type_name for per_type in (cold_keys, dropped_keys) for type_name, names in per_type.items() if names}
    partial_types = shared_types & ({_type_of(key) for key in cold_started | dropped} | unequal)
    report = TokenRosterReport(
        loaded_types=tuple(sorted(shared_types - partial_types)),
        cold_started_types=tuple(sorted(target_types - source_types)),
        dropped_types=tuple(sorted(source_types - target_types)),
        cold_started_modules=tuple(sorted(key for key in cold_started if _type_of(key) is None)),
        partial_types=tuple(sorted(partial_types)),
        loaded_parameters=tuple(sorted(loaded)),
        missing_parameters=tuple(sorted(target_keys - source_keys)),
        cold_started_parameters=tuple(sorted(cold_started)),
        dropped_parameters=tuple(sorted(dropped)),
        keyed_parameters=tuple(sorted(keyed)),
        carried_keys=MappingProxyType(carried_keys),
        cold_keys=MappingProxyType(cold_keys),
        dropped_keys=MappingProxyType(dropped_keys),
        carried_traits=MappingProxyType(carried_traits),
        cold_traits=MappingProxyType(cold_traits),
        dropped_traits=MappingProxyType(dropped_traits),
    )
    if parameter_policy == "strict_complete" and not report.is_clean:
        identity_types = sorted(
            type_name
            for per_type in (report.cold_keys, report.dropped_keys, report.cold_traits, report.dropped_traits)
            for type_name, names in per_type.items()
            if names
        )
        refusal = "".join(
            f" The source and target declare different `{type_name}` identities. Only in the source: "
            f"{_names(report.dropped_keys, type_name)}. Only in the target: {_names(report.cold_keys, type_name)}. "
            f"Traits only in the source: {_names(report.dropped_traits, type_name)}. Only in the target: "
            f"{_names(report.cold_traits, type_name)}."
            for type_name in dict.fromkeys(identity_types)
        )
        if refusal:
            refusal += (
                " Learned identity is carried by declaration id and traits by name. Use the partial policy to carry the "
                "shared ones and cold-start the rest."
            )
        raise ValueError(
            f"Token transfer strict_complete requires a complete parameter match: "
            f"cold-started target parameters {report.cold_started_parameters}, discarded source parameters "
            f"{report.dropped_parameters}.{refusal}"
        )

    _validate_token_transfer_destinations(target_parameters, network.named_buffers(), loaded | set(keyed))

    # Validate copyability too: matching shapes alone do not make tensors
    # copyable (for example, a tensor on the meta device has no data).
    with torch.no_grad():
        prepared: dict[str, torch.Tensor] = {}
        for key in sorted(loaded):
            try:
                prepared[key] = torch.empty_like(target_parameters[key]).copy_(source_state[key])
            except (RuntimeError, NotImplementedError, TypeError) as exc:
                raise ValueError(f"Token transfer parameter {key!r} cannot be copied to the target") from exc
        prepared.update(keyed)
        for key, value in prepared.items():
            target_parameters[key].copy_(value)

    if identities is not None:
        logger.info("token-net transfer identities: %s", report.identity_line)
    if not report.is_clean:
        logger.warning(
            "token-net roster mismatch at cross-universe load: loaded types %s; partial types %s; "
            "cold-started types %s; dropped types %s; cold-started parameters %s; discarded source parameters %s. %s",
            report.loaded_types,
            report.partial_types,
            report.cold_started_types,
            report.dropped_types,
            report.cold_started_parameters,
            report.dropped_parameters,
            report.identity_line,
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
    _, checkpoint = load_checkpoint_publication(checkpoint_path, source_run_id=None, requested_mode="learned_fresh_episode")
    return checkpoint


def _validate_native_replay_header(population: Mapping[str, Any]) -> None:
    from townlet.population.vectorized import POPULATION_CHECKPOINT_FORMAT_VERSION, POPULATION_CHECKPOINT_KEYS
    from townlet.training.prioritized_replay_buffer import (
        PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION,
        PRIORITIZED_REPLAY_BUFFER_KIND,
        PRIORITIZED_REPLAY_BUFFER_STATE_KEYS,
    )
    from townlet.training.replay_buffer import REPLAY_BUFFER_FORMAT_VERSION, REPLAY_BUFFER_KIND, REPLAY_BUFFER_STATE_KEYS
    from townlet.training.sequential_replay_buffer import (
        SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION,
        SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION,
        SEQUENTIAL_REPLAY_BUFFER_KIND,
        SEQUENTIAL_REPLAY_BUFFER_STATE_KEYS,
        decode_sequential_replay_policy,
    )

    if type(population["version"]) is not int or population["version"] != POPULATION_CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported population checkpoint version: {population['version']!r}, expected={POPULATION_CHECKPOINT_FORMAT_VERSION}"
        )
    population_keys = set(population)
    if population_keys != POPULATION_CHECKPOINT_KEYS:
        raise ValueError(
            "Population checkpoint key set mismatch: "
            f"missing={sorted(POPULATION_CHECKPOINT_KEYS - population_keys)}, "
            f"unknown={sorted(population_keys - POPULATION_CHECKPOINT_KEYS)}."
        )
    replay = population["replay_buffer"]
    if not isinstance(replay, dict):
        raise ValueError("native replay requires configured captured data")
    kind = replay["replay_kind"]
    if kind == REPLAY_BUFFER_KIND:
        version, keys = REPLAY_BUFFER_FORMAT_VERSION, REPLAY_BUFFER_STATE_KEYS
    elif kind == PRIORITIZED_REPLAY_BUFFER_KIND:
        version, keys = PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION, PRIORITIZED_REPLAY_BUFFER_STATE_KEYS
    elif kind == SEQUENTIAL_REPLAY_BUFFER_KIND:
        version, keys = SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION, SEQUENTIAL_REPLAY_BUFFER_STATE_KEYS
        if "priority_state" in replay:
            version, keys = SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION, keys | {"priority_state"}
    else:
        raise ValueError("unsupported native replay family")
    actual_version = replay.get("format_version")
    if type(actual_version) is not int or actual_version != version:
        raise ValueError(f"unsupported native {kind} replay format_version {actual_version!r}; expected {version}")
    if set(replay) != keys:
        raise ValueError("unsupported native replay fields")
    if kind == SEQUENTIAL_REPLAY_BUFFER_KIND:
        decode_sequential_replay_policy(replay["replay_options"], format_version=version)


def _validate_source(checkpoint: Any, *, run_id: str) -> CheckpointBoundary:
    validate_demo_checkpoint_payload(checkpoint)
    if checkpoint["run_id"] != check_run_id(run_id):
        raise ValueError("checkpoint belongs to another source run")
    nullable = {field.key for level in (False, True) for field in checkpoint_fields(level) if field.nullable}
    for name in demo_checkpoint_keys():
        if name.endswith("_hash") and (checkpoint[name] is not None or name not in nullable):
            digest_identity(checkpoint[name], name)
    try:
        world = checkpoint["native_boundary"]["world_state"]
        roster = WorldRosterDeclaration.from_dict(world["world_roster"])
        identity = checkpoint["run_identity"]
        if len(roster.world_ids) != identity["worlds"] or world["training_seed"] != identity["seed"]:
            raise ValueError("checkpoint native world roster or seed disagrees with run identity")
        execution = world_execution_identity(resume_gate_hash(checkpoint), roster, identity["seed"])
        if world["execution_identity"] != execution:
            raise ValueError("checkpoint native world execution identity disagrees with resume gates")
        validate_demo_checkpoint_runtime_fields(
            checkpoint,
            num_agents=len(roster.world_ids),
        )
        validate_demo_continuation_fields(checkpoint)
        rng = checkpoint["native_boundary"].get("rng_state")
        if not isinstance(rng, dict) or not isinstance(rng.get("torch_cuda"), dict):
            raise ValueError("malformed native RNG device mapping in checkpoint rng_state")
        validate_demo_native_boundary(checkpoint, cuda_devices=tuple(rng["torch_cuda"]))
        pop = checkpoint["population_state"]
        child_identity = pop["universe_metadata"]
        for name in ("observation_schema_hash", "action_dim", "agent_state_names"):
            if type(checkpoint[name]) is not type(child_identity[name]) or checkpoint[name] != child_identity[name]:
                raise ValueError(f"checkpoint {name} disagrees with population identity")
        _validate_native_replay_header(pop)
        validate_training_evidence(checkpoint)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("malformed checkpoint native child") from exc
    return CheckpointBoundary.validate(checkpoint)


def read_publication_digest(path: Path) -> str:
    """Read a sidecar under the caller's directory lock without opening the checkpoint."""
    try:
        return digest_identity(_digest_path(path).read_text(encoding="utf-8").strip(), "publication digest")
    except FileNotFoundError as error:
        raise ValueError(f"Missing checksum file for {path}. Expected {_digest_path(path)}.") from error
    except (OSError, ValueError) as error:
        raise ValueError(f"Invalid checkpoint {path}: cannot read its digest sidecar: {error}") from error


def recorded_device(checkpoint: Mapping[str, Any]) -> str:
    """The device a checkpoint's run trained on: its curiosity BANK's declared ``source_device``."""
    device = checkpoint["population_state"]["exploration_state"]["bank"]["source_device"]
    if type(device) is not str:
        raise ValueError("checkpoint recorded device must be a string")
    return device


def _restore_onto(device: torch.device) -> Callable[[Any, str], Any]:
    """Map storages saved on another accelerator onto ``device``; keep the rest where they were saved.

    A same-device load is exactly the unmapped load, and CPU storages (RNG states, serialized
    replay) stay on the CPU. Only an accelerator location this process does not use moves, so a
    checkpoint reaches the engine's device-profile check instead of a raw deserialize error.
    """
    target = str(device)

    def restore(storage: Any, location: str) -> Any:
        if location in ("cpu", target):
            return None
        return torch.serialization.default_restore_location(storage, target)

    return restore


def _load_publication(path: Path, *, source_run_id: str | None) -> tuple[CheckpointRef, dict[str, Any]]:
    try:
        sequence, next_episode = filename_boundary(path)
        digest = read_publication_digest(path)
        if _compute_sha256(path) != digest:
            raise ValueError("checkpoint digest mismatch")
        checkpoint = safe_torch_load(path, map_location=_restore_onto(process_device()), allow_unsafe_pickle=True)
        if source_run_id is None:
            source_run_id = check_run_id(checkpoint["run_id"])
        boundary = _validate_source(checkpoint, run_id=source_run_id)
        if boundary.checkpoint_sequence != sequence:
            raise ValueError("checkpoint filename sequence disagrees with publication boundary")
        if boundary.next_episode != next_episode:
            raise ValueError("checkpoint filename next episode disagrees with publication boundary")
        device = recorded_device(checkpoint)
    except (OSError, ValueError, EOFError, RuntimeError, pickle.UnpicklingError, AttributeError, ImportError, KeyError, TypeError) as error:
        raise ValueError(f"Invalid checkpoint {path}: {error}") from error
    return CheckpointRef(path, source_run_id, boundary.checkpoint_sequence, boundary.next_episode, digest, device), checkpoint


def load_checkpoint_for_mode(path: Path, *, source_run_id: str, requested_mode: LoadMode) -> dict[str, Any]:
    """Read a current source publication before a mode-specific consumer prepares its target."""
    _, checkpoint = load_checkpoint_publication(path, source_run_id=source_run_id, requested_mode=requested_mode)
    return checkpoint


def load_checkpoint_publication(path: Path, *, source_run_id: str | None, requested_mode: LoadMode) -> tuple[CheckpointRef, dict[str, Any]]:
    load_mode(requested_mode)
    if source_run_id is not None:
        check_run_id(source_run_id)
    with _demo_checkpoint_lock(path.parent, operation=fcntl.LOCK_SH):
        return _load_publication(path, source_run_id=source_run_id)


def authorize_checkpoint_scope(
    checkpoint: Mapping[str, Any],
    *,
    run_id: str,
    universe: CompiledUniverse,
    level_name: str,
    descriptor: WorldCuriosityDescriptor,
) -> None:
    """Bind the saved runtime, BANK and world to the receiving training scope."""
    from townlet.exploration.curiosity_checkpoint import CURIOSITY_BANK_SCHEMA

    identity = universe.get_level(level_name).run.identity
    if checkpoint["run_id"] != run_id or checkpoint["run_identity"] != identity.model_dump():
        raise ValueError("checkpoint source run identity mismatch")
    world = checkpoint["native_boundary"]["world_state"]
    roster = WorldRosterDeclaration.from_dict(world["world_roster"])
    seed = identity.seed
    execution = world_execution_identity(universe.resume_hash_for_level(level_name), roster, seed)
    validate_world_snapshot(world, world["kind"], roster, seed, execution)
    policy = universe.exploration_policy_for_level(level_name)
    try:
        pop = checkpoint["population_state"]
        runtime = pop["exploration_state"]
        bank = runtime["bank"]
        if runtime["schema"] != EXPLORATION_RUNTIME_SCHEMA:
            raise ValueError(f"Unsupported checkpoint curiosity runtime version: {runtime['schema']!r}")
        if bank["schema"] != CURIOSITY_BANK_SCHEMA:
            raise ValueError(f"Unsupported checkpoint curiosity BANK version: {bank['schema']!r}")
        saved = WorldCuriosityDescriptor.from_dict(bank["descriptor"])
        expected_policy = canonical_bytes(policy.to_dict())
        if (
            canonical_bytes(runtime["policy"]) != expected_policy
            or canonical_bytes(bank["policy"]) != expected_policy
            or bank["policy_identity"] != policy.policy_identity
        ):
            raise ValueError("checkpoint source curiosity policy disagrees with selected run")
        expected = WorldCuriosityDescriptor.from_policy(
            policy,
            world_ids=descriptor.world_ids,
            observation_dim=pop["universe_metadata"]["obs_dim"],
            action_dim=checkpoint["action_dim"],
            training_seed=seed,
        )
        if saved != expected or descriptor != expected or world["destination_lane_binding"] != world_binding(descriptor.world_ids):
            raise ValueError("checkpoint curiosity descriptor or ordered world binding mismatch")
    except (KeyError, TypeError) as error:
        raise ValueError("malformed checkpoint curiosity ownership") from error


def _latest_publication(found: Mapping[int, Path], run_id: str) -> CheckpointRef | None:
    if not found:
        return None
    ref, _ = _load_publication(found[max(found)], source_run_id=run_id)
    return ref


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _inherit_publication_access(previous: Path, staged: Path) -> None:
    """Carry one file's owner, group, mode and access ACL to its successor."""
    source = previous.stat()
    target = staged.stat()
    if (source.st_uid, source.st_gid) != (target.st_uid, target.st_gid):
        os.chown(staged, source.st_uid, source.st_gid)
    staged.chmod(stat.S_IMODE(source.st_mode))
    acl = "system.posix_acl_access"
    if acl in os.listxattr(previous):
        os.setxattr(staged, acl, os.getxattr(previous, acl))
    elif acl in os.listxattr(staged):
        os.removexattr(staged, acl)


def _publication_members(folder: Path) -> tuple[dict[int, Path], dict[int, Path]]:
    """Validate names and pair each sequence with at most one digest under the writer lock."""
    found = publications(folder)
    sidecars = {}
    for pattern in CHECKPOINT_GLOBS:
        for sidecar in folder.glob(pattern + ".sha256"):
            number, _ = filename_boundary(sidecar.with_suffix(""))
            if number in sidecars or (number in found and sidecar != _digest_path(found[number])):
                raise ValueError(f"Ambiguous checkpoint digest sidecar: {sidecar}")
            sidecars[number] = sidecar
    for path in (*found.values(), *sidecars.values()):
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError(f"Invalid checkpoint publication member: {path}")
    return found, sidecars


def plan_checkpoint_cleanup(folder: Path, *, sequence: int, rewind: bool) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """Inspect publication members under the run writer lock without changing the store."""
    found, sidecars = _publication_members(folder)
    cut = []
    for number in sorted(found.keys() | sidecars.keys(), reverse=True):
        if number > sequence:
            if number in found:
                if not rewind:
                    raise ValueError(f"Checkpoint publication appeared after selection: {found[number]}")
                cut.append(found[number])
            if number in sidecars:
                cut.append(sidecars[number])
    staging = tuple(folder.glob(CHECKPOINT_STAGING_PREFIX + "*"))
    for path in staging:
        if not stat.S_ISDIR(path.lstat().st_mode):
            raise ValueError(f"Invalid checkpoint staging directory: {path}")
    return tuple(cut), staging


def rewind_checkpoint_publications(folder: Path, *, paths: tuple[Path, ...]) -> None:
    """Delete preflighted tail members after the frontier has been lowered."""
    with _demo_checkpoint_lock(folder, operation=fcntl.LOCK_EX):
        for path in paths:
            path.unlink()
        _fsync(folder)


def clean_checkpoint_staging(folder: Path, *, paths: tuple[Path, ...]) -> None:
    with _demo_checkpoint_lock(folder, operation=fcntl.LOCK_EX):
        for staged in paths:
            shutil.rmtree(staged)


def publish_next_checkpoint(directory: Path, capture: dict[str, Any], *, run_id: str, save_reason: SaveReason) -> CheckpointRef:
    """Publish the next immutable sequence. An orphaned sidecar alone is never discoverable."""
    captured = _validate_source(capture, run_id=run_id)
    if captured.save_reason != "capture" or save_reason == "capture":
        raise ValueError("publication requires an owned capture and explicit save reason")
    CheckpointBoundary.from_native(capture, checkpoint_sequence=1, save_reason=save_reason)
    folder = run_directory(directory, run_id)
    folder.mkdir(parents=True, exist_ok=True)
    _fsync(directory)
    with _demo_checkpoint_lock(folder, operation=fcntl.LOCK_EX):
        found, sidecars = _publication_members(folder)
        latest = _latest_publication(found, run_id)
        sequence = 1
        if latest is not None:
            if captured.next_episode < latest.next_episode:
                raise ValueError("checkpoint publication would regress the run boundary")
            sequence = latest.sequence + 1
        dest = checkpoint_path(directory, run_id=run_id, sequence=sequence, next_episode=captured.next_episode)
        # A crash between sidecar replacement and payload linking leaves this
        # sequence free only for a retry at the same boundary.
        if sequence in sidecars and sidecars[sequence] != _digest_path(dest):
            raise ValueError(
                f"Conflicting checkpoint digest {sidecars[sequence]} for save {sequence}. "
                "Retry the same episode boundary or resume training to clean up the interrupted save."
            )
        payload = dict(capture)
        stamp_checkpoint_boundary(
            payload,
            run_id=run_id,
            checkpoint_sequence=sequence,
            save_reason=save_reason,
        )
        with TemporaryDirectory(dir=folder, prefix=CHECKPOINT_STAGING_PREFIX) as staging:
            staged = Path(staging) / dest.name
            torch.save(payload, staged)
            digest = persist_checkpoint_digest(staged)
            sidecar = _digest_path(staged)
            if latest is not None:
                _inherit_publication_access(latest.path, staged)
                _inherit_publication_access(_digest_path(latest.path), sidecar)
            _fsync(staged)
            _fsync(sidecar)
            sidecar.replace(_digest_path(dest))
            _fsync(folder)
            os.link(staged, dest)
            _fsync(folder)
        return CheckpointRef(dest, run_id, sequence, captured.next_episode, digest, recorded_device(payload))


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
    map_location: torch.device | str | Callable[[Any, str], Any] | None = None,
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
        from numpy._core.multiarray import scalar as np_scalar

        torch.serialization.add_safe_globals([np.dtype, np_scalar])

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
