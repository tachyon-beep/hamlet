"""Demo runner for multi-day training."""

from __future__ import annotations

import copy
import json
import logging
import os
import signal
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, NoReturn

import torch

from townlet.config.exploration_policy import ExplorationRuntime, ResolvedExplorationPolicy, build_exploration
from townlet.config.resolved_launch import resolve_launch
from townlet.config.run_config import MAX_RUN_COUNT, RecordingConfig
from townlet.config.world_roster import WorldRecord, WorldRosterDeclaration, canonical_hash
from townlet.curriculum.base import CurriculumManager
from townlet.curriculum.completion import CompletionCurriculum
from townlet.curriculum.factory import build_curriculum
from townlet.curriculum.practice_state import PracticeDecision, PracticeState
from townlet.demo import sink_truncation
from townlet.demo.attempts import new_attempt_id
from townlet.demo.database import (
    CheckpointFrontier,
    DemoDatabase,
    inspect_training_database,
    read_checkpoint_frontier,
    read_metrics_identity,
)
from townlet.demo.effective_telemetry import (
    HPARAMS_SCHEMA_VERSION,
    LAUNCH_OVERRIDES_KEY,
    effective_training_hparams,
    encode_effective_telemetry,
    encode_launch_overrides,
)
from townlet.demo.policy_transfer import PolicyTransfer
from townlet.demo.run_identity import (
    TrainingRun,
    publish_training_run,
    publish_transfer_report,
    require_transfer_checkpoint,
    run_identity_path,
    stage_training_run,
    training_event_directory,
    transfer_report_path,
)
from townlet.demo.run_lock import run_writer_lock
from townlet.demo.training_feed import FeedRequest, TrainingFeed, discard_feed
from townlet.determinism import seed_all
from townlet.device import process_device
from townlet.environment.interaction import interaction_record
from townlet.environment.reward_ledger import NonFiniteRewardError, derive_composition, reward_inputs_for_lane
from townlet.environment.vectorized_env import VectorizedHamletEnv, WorldBoundaryAuthority, WorldReceiptIssuer
from townlet.exploration.curiosity_checkpoint import initial_receipt_state, require_device_profile
from townlet.exploration.world_curiosity_state import WorldCuriosityDescriptor
from townlet.measures import WorldEnding, measure_episode, validate_progress
from townlet.population.runtime_registry import OwnedSinkBatch, OwnedSinkLane, TrainingStatus
from townlet.population.vectorized import VectorizedPopulation
from townlet.recording.data_structures import EpisodeMetadata, RecordedPosition
from townlet.recording.receipts import RecordingDrainError
from townlet.substrate.base import MoveRequestError
from townlet.training.accounting import StopReason, TrainingResult, WorkBoundary, checkpoint_description, delta, record_budget_cut
from townlet.training.candidate import CandidateDecision, CandidateState, Weights, candidate_rule_hash
from townlet.training.checkpoint_utils import (
    CHECKPOINT_FORMAT_VERSION,
    DeclaredHorizonVerdict,
    assert_checkpoint_identity,
    attach_binding_degradations,
    attach_universe_metadata,
    authorize_checkpoint_scope,
    clean_checkpoint_staging,
    load_checkpoint_publication,
    plan_checkpoint_cleanup,
    publish_next_checkpoint,
    recorded_seed_refusal,
    rewind_checkpoint_publications,
    stamp_checkpoint_boundary,
    validate_demo_checkpoint_payload,
    validate_demo_checkpoint_runtime_fields,
    validate_demo_continuation_fields,
    validate_demo_native_boundary,
)
from townlet.training.clock_ledger import ClockLedger
from townlet.training.episode import (
    CompletionReason,
    EpisodeCompletion,
    LaneEnding,
    LaneOutcome,
    RunnerCompletionReason,
    freeze_lane_outcome,
)
from townlet.training.execution_profile import EXECUTION_PROFILES_KEY, current_profile, profile_changes
from townlet.training.load_modes import (
    CheckpointRef,
    SaveReason,
    check_checkpoint_sequence,
    checkpoint_path,
    recording_root_locator,
    run_directory,
    select_latest_checkpoint,
    select_rewind_checkpoint,
)
from townlet.training.native_rng import NativeRNGState
from townlet.training.opportunity import TrainingOpportunity, forced_by_bounds, training_opportunity
from townlet.training.replay_buffer import CapturedRows
from townlet.training.telemetry import (
    DriveTelemetry,
    EpisodeScalars,
    EpisodeTelemetry,
    InteractionTelemetry,
    OfferCounts,
    episode_scalars,
)
from townlet.training.tensorboard_logger import OwnedEpisodeDisplay, TensorBoardLogger
from townlet.universe.advisories import level_advisories
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compilers.terminals import event_record
from townlet.universe.dto.token_spec import degraded_lines
from townlet.universe.error_codes import DiagnosticSeverity
from townlet.universe.inspection import execution_lines, execution_summary
from townlet.universe.storage import learner_storage, require_storage, world_storage
from townlet.world.expression.domain import ExpressionDomainError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _LoadedModel:
    checkpoint: CheckpointRef
    optimizer_baseline: int


@dataclass(frozen=True)
class _EpisodePrefix:
    observations: torch.Tensor
    state: torch.Tensor
    step_counts: torch.Tensor
    completions: tuple[EpisodeCompletion | None, ...]
    native_outcomes: tuple[LaneOutcome, ...]
    intrinsic_scales: torch.Tensor
    epsilon: torch.Tensor
    affordance_visits: dict[str, int]
    custom_action_uses: dict[str, int]
    vector_steps: int
    live_transitions: int
    clocks: ClockLedger
    survival_by_agent: Mapping[str, int]
    td_observation: tuple[int, float] | None
    # The population's immutable telemetry value as of this prefix (a reference, not a copy).
    telemetry: EpisodeTelemetry
    # The runner's per-term drive sums over this prefix's ticks (immutable).
    drive: DriveTelemetry
    # Every world's resolved, interrupted and completed decisions over this prefix's ticks (immutable).
    interactions: InteractionTelemetry


@dataclass(frozen=True)
class _OpenAttempt:
    """The attempt being played, until its batch is accepted or withdrawn."""

    attempt_id: str
    batch_episode: int
    entry_ticks: int


def _raise_with_secondary_failure(primary: BaseException, secondary: BaseException) -> NoReturn:
    if primary is secondary:
        raise primary
    cause = primary.__cause__
    if cause is not None and cause is not secondary:
        raise primary from BaseExceptionGroup("Training and finalization failures", [cause, secondary])
    raise primary from secondary


def resolve_training_status(*, failed: bool, should_shutdown: bool, budget_reached: bool, episodes_reached: bool) -> str:
    """Name how a training loop ended; a graceful stop short of its budget is not ``completed``.

    A shutdown request truncates the episode it lands in, so it outranks the episode
    limit: only a reached transition budget makes a shut-down run ``completed``.
    """
    if failed:
        return "failed"
    if budget_reached:
        return "completed"
    if should_shutdown:
        return "interrupted"
    if episodes_reached:
        return "completed"
    raise ValueError("training loop exited without a terminal cause")


def periodic_checkpoint_due(*, completed: int, interval: int) -> bool:
    """Count only committed nonempty batches against the resolved positive interval."""
    return completed > 0 and completed % interval == 0


def decide_live_agent_budget(*, completed: int, live_agents: int, budget: int) -> tuple[bool, int]:
    """Decide whether one indivisible vector step fits a live-agent transition budget.

    Returns ``(may_step, shortfall)``. The shortfall is non-zero only when the
    remaining budget cannot fit all currently live lanes, so callers stop before
    the vector step rather than overshooting or injecting a partial batch.
    """
    values = {"completed": completed, "live_agents": live_agents, "budget": budget}
    for name, value in values.items():
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} must be an integer")
    if completed < 0:
        raise ValueError("completed must be non-negative")
    if live_agents <= 0:
        raise ValueError("live_agents must be positive")
    if budget <= 0:
        raise ValueError("budget must be positive")
    if completed > budget:
        raise ValueError("completed cannot exceed budget")
    remaining = budget - completed
    return (True, 0) if live_agents <= remaining else (False, remaining)


def _restore_training_boundary(
    checkpoint: dict[str, Any],
    *,
    population: VectorizedPopulation,
    boundary: WorldBoundaryAuthority,
    boundary_owner: object,
    world_roster: WorldRosterDeclaration,
    native_rng: NativeRNGState,
) -> WorldRecord:
    from townlet.exploration.curiosity_checkpoint import validate_curriculum_samples

    env, curriculum = population.env, population.curriculum
    native = checkpoint["native_boundary"]
    if native["kind"] == "INITIAL":
        mode = "initial"
    else:
        mode = "completed_boundary"
    world = native["world_state"]
    state = checkpoint["population_state"]["exploration_state"]
    population.exploration.validate_restore_data(state=state, mode=mode)
    if world["execution_identity"] != env.semantic_execution_identity:
        raise ValueError("checkpoint world identity disagrees with the receiving environment")
    plan = population.prepare_native_checkpoint_data(checkpoint["population_state"], mode=mode)
    replay_data = population.replay_buffer.stage_native_restore(
        population.native_replay_restore_state(plan=plan), expected_obs_dim=env.observation_dim, parent_plan=plan, lineage=None
    )
    curriculum_data = curriculum.prepare_native_state(checkpoint["curriculum_state"], parent_plan=plan)
    rng_data = native_rng.prepare(native["rng_state"], parent=population, parent_plan=plan)
    world_prepared = env.prepare_world_restore(
        kind=native["kind"],
        state=world,
        world_roster=world_roster,
        destination_world_ids=env.world_ids,
        semantic_execution_identity=env.semantic_execution_identity,
    )
    progress = curriculum.bind_native_boundary(
        prepared=curriculum_data,
        parent_plan=plan,
        world=world_prepared.state,
        destination_world_ids=env.world_ids,
        measure=env.universe.get_level(env.level_name).progress_declaration,
    )
    producer = {world_id: lane for lane, world_id in enumerate(world_prepared.state["destination_lane_binding"]["world_ids"])}
    persistent_data = env.vfs_registry.prepare_native_persistent_state(
        checkpoint["vfs_persistent_state"], env=env, parent_plan=plan, producer_rows=tuple(producer[world_id] for world_id in env.world_ids)
    )

    def validate_parent_restore(*, prepared: Any, curiosity_state: Any) -> None:
        if prepared is not world_prepared:
            raise ValueError("Native parent comparator received another world preparation")
        population.validate_native_parent_restore(plan=plan, prepared=prepared, curiosity_state=curiosity_state)
        validate_curriculum_samples(curiosity_state, progress)

    def finalize_component(*, restored: Any) -> None:
        population.install_native_model_data(plan=plan, attempt=attempt, restored=restored)
        population.replay_buffer.install_native_restore(replay_data, parent_plan=plan, attempt=attempt, restored=restored, lineage=None)
        curriculum.install_native_state(prepared=curriculum_data, parent_plan=plan, attempt=attempt, restored=restored)
        env.vfs_registry.install_native_persistent_state(
            prepared=persistent_data, env=env, parent_plan=plan, attempt=attempt, restored=restored
        )
        native_rng.install(prepared=rng_data, parent_plan=plan, attempt=attempt, restored=restored)
        population.finish_native_checkpoint_data(plan=plan, attempt=attempt, restored=restored)

    with boundary.restore_runtime_attempt(
        prepared=world_prepared,
        runtime=population.exploration,
        validate_parent_restore=validate_parent_restore,
        finalize_component=finalize_component,
    ) as attempt:

        with population.native_restore_cadence(plan=plan, prepared=world_prepared):
            attempt.prepare_child(state=state, mode=mode)
        receipt = WorldReceiptIssuer(owner=boundary_owner).issue(
            kind="restored_boundary", payload={"kind": native["kind"], "state": world, "prepared": world_prepared}
        )
        attempt.issue_release(boundary=receipt)
        with population.native_restore_cadence(plan=plan, prepared=world_prepared):
            attempt.install_child()
        attempt.install_world()
        release = attempt.finish()
    return release


class DemoRunner:
    """Orchestrates multi-day demo training with checkpointing."""

    HEARTBEAT_INTERVAL = 10
    SUMMARY_INTERVAL = 50

    def __init__(
        self,
        config_dir: Path | str,
        db_path: Path | str,
        checkpoint_dir: Path | str,
        max_episodes: int | None = None,
        *,
        level_name: str | None = None,
        rewind_to_sequence: int | None = None,
        transfer: PolicyTransfer | None = None,
        max_environment_steps: int | None = None,
        training_feed: FeedRequest | None = None,
    ):
        """Initialize demo runner.

        Args:
            config_dir: Authored experiment root or direct levels/<name> directory.
            level_name: Explicit level selection; may be inferred only when unambiguous.
            db_path: Path to SQLite database
            checkpoint_dir: Directory for checkpoint files
            max_episodes: Explicit runtime limit; omission uses the selected run's declared episode count.
            rewind_to_sequence: Explicit retained checkpoint to resume from, discarding newer ones.
            transfer: Install a donor policy before the initial boundary of a new run.
            max_environment_steps: Optional summed-live-agent transition budget.
                A vector step is taken only when every currently live lane fits.
            training_feed: Write a bounded feed of one world's decisions for viewers (``townlet.demo.training_feed``).
                Training is the same with and without it.
        """
        # Resolve and validate before allocating runtime files/logger resources.
        if max_episodes is not None and (type(max_episodes) is not int or not 0 <= max_episodes <= MAX_RUN_COUNT):
            raise ValueError(f"max_episodes must be a non-negative integer or None (at most {MAX_RUN_COUNT})")
        self.resolved_launch = resolve_launch(Path(config_dir), level_name=level_name)
        self.config_dir = self.resolved_launch.root
        self.level_name = self.resolved_launch.level_name
        self.compiled: CompiledUniverse = self.resolved_launch.compiled
        self._level = self.compiled.get_level(self.level_name)
        # What the level declares. `select_run_seed` replaces `compiled` and `level` with the launch view.
        self.declared_run = self._level.run.identity
        self.run_config_origin = self.resolved_launch.declaration_origins[f"levels/{self.level_name}/run"]
        overrides = {}
        if max_episodes is not None:
            overrides["max_episodes"] = max_episodes
        self.launch_overrides = MappingProxyType(overrides)
        self.db_path = Path(db_path)
        self.checkpoint_dir = Path(checkpoint_dir)
        self._resume_checkpoint: CheckpointRef | None = None
        self._resume_selected = False
        self._published_checkpoint: CheckpointRef | None = None
        self._starting = ClockLedger()
        self._published = self._captured = WorkBoundary(self._starting, 0, 0, None)
        self._interruptions = 0
        self._initial_budget_cuts = 0
        self._opportunity: TrainingOpportunity | None = None
        self._result: TrainingResult | None = None
        self._run_lock_held = False
        if rewind_to_sequence is not None:
            check_checkpoint_sequence(rewind_to_sequence)
        self.rewind_to_sequence = rewind_to_sequence
        if training_feed is not None and training_feed.world_id not in self.world_roster.world_ids:
            raise ValueError(
                f"This run has no world {training_feed.world_id!r} to follow. Its worlds are {', '.join(self.world_roster.world_ids)}."
            )
        self._feed_request = training_feed
        self._feed: TrainingFeed | None = None
        self.transfer = transfer
        self._transfer_report_digest: str | None = None
        self._require_fresh_transfer_run()
        if max_environment_steps is not None and (type(max_environment_steps) is not int or not 0 < max_environment_steps <= MAX_RUN_COUNT):
            raise ValueError(f"max_environment_steps must be a positive integer or None (at most {MAX_RUN_COUNT})")
        self.max_environment_steps = max_environment_steps
        self.completed_live_agent_steps = 0
        self.environment_step_budget_shortfall = 0
        self.environment_step_budget_reached = False

        self._lifecycle_lock = threading.RLock()
        self._closed = False
        self._cleanup_error: BaseException | None = None
        self._recorder_drained = False
        self._drain_error: RecordingDrainError | None = None
        self._drain_interrupt: KeyboardInterrupt | None = None
        self._terminal_status: str | None = None
        self._repair_terminal_event = False
        self._declared_horizon_verdict: DeclaredHorizonVerdict = {"status": "pending"}
        #: Where the learner stands in its practice plan, None on a level without one.
        self._practice: PracticeState | None = None
        if self._level.practice_program is not None:
            self._practice = PracticeState.initial(self._level.practice_program)
        self._candidates = CandidateState.initial(candidate_rule_hash(self._level))
        #: The execution profiles the retained work was trained under, oldest first (``townlet.training.execution_profile``).
        self._execution_profiles: list[dict[str, Any]] = []
        self._last_owned_batch_episode: int | None = None
        self._committed_checkpoint_sequence: int | None = None
        self._loaded_model: _LoadedModel | None = None
        self._final_checkpoint_episode: int | None = None
        self._last_episode_scalars: EpisodeScalars | None = None
        # The last published batch episode's offer counts, one mapping per lane.
        self._last_offer_counts: tuple[dict[str, OfferCounts], ...] = ()

        self.training_run: TrainingRun
        self.on_outputs_preflight: Callable[[], None] | None = None
        self.on_outputs_admitted: Callable[[], None] | None = None

        self.max_episodes = self._level.run.identity.episodes if max_episodes is None else max_episodes

        self.current_episode = 0

        # Initialize components (will be created in run())
        self.env: VectorizedHamletEnv | None = None
        self.population: VectorizedPopulation | None = None
        self.curriculum: CurriculumManager | None = None
        self._retained_boundary: dict[str, Any] | None = None
        self.exploration: ExplorationRuntime | None = None
        self.boundary_work: dict[str, Any] = {}
        self._completing_episode = False
        self._pending_completion: int | None = None
        self._open_attempt: _OpenAttempt | None = None
        self.episode_termination: tuple[LaneEnding, ...] = ()
        self.recorder = None  # Episode recorder (initialized if recording enabled)
        self._recording_output: Path | None = None
        self._recording_locator: Path | None = None

        # Shutdown flag; run() owns the process signal handlers only while it runs.
        self.should_shutdown = False
        self._previous_signal_handlers: dict[int, Any] = {}

    @property
    def level(self) -> CompiledUniverse.LevelMetadata:
        """Inspect the selected launch without handing out the training loop's bound level."""
        return self.compiled.get_level(self.level_name)

    def select_run_seed(self, seed: int) -> None:
        """Train this launch on an explicit seed in place of the level's declared one.

        Call once, before ``run()``. The launch then equals one of a pack that declares this seed:
        every seeded stream, the level's ``run_hash`` and the checkpoints' run identity use it.
        The pack, its artifact and its ``config_hash`` are unchanged, and the launch record
        states the override. Resuming the run selects the same seed again.
        """
        with self._lifecycle_lock:
            if "seed" in self.launch_overrides or self._run_lock_held or self.env is not None or self._closed:
                raise RuntimeError("A run seed is selected once, before the run starts")
            self.compiled = self.compiled.with_run_seed(self.level_name, seed)
            self._level = self.compiled.get_level(self.level_name)
            self.launch_overrides = MappingProxyType({**self.launch_overrides, "seed": seed})

    def _launch_overrides_record(self) -> str:
        """State this launch's seed and episode bound as declared, overridden and effective."""
        overrides: dict[str, int | None] = {"seed": None, "max_episodes": None, **self.launch_overrides}
        return encode_launch_overrides(
            declared=self.declared_run,
            seed_override=overrides["seed"],
            episodes_override=overrides["max_episodes"],
            seed=self._level.run.identity.seed,
            episodes=self.max_episodes,
        )

    def _require_recorded_seed(self, checkpoint: Mapping[str, Any]) -> None:
        """A run keeps the seed it started on: refuse a launch that selects another."""
        refusal = recorded_seed_refusal(
            checkpoint,
            selected=self._level.run.identity.seed,
            declared=self.declared_run.seed,
            overridden="seed" in self.launch_overrides,
        )
        if refusal is not None:
            raise ValueError(
                f"Cannot resume the run declared at {self.run_config_origin}: {refusal} to resume, "
                "or start a new run with an unused metrics database and checkpoint directory."
            )

    @property
    def world_roster(self) -> WorldRosterDeclaration:
        """Use the selected level's training identities for every output and restore."""
        return self._level.run.identity.world_roster

    @property
    def _checkpoint_namespace(self) -> Path:
        return run_directory(self.checkpoint_dir.absolute(), self.training_run.run_id)

    @property
    def recordings_root(self) -> Path:
        """Stable root of indexed recording locators, even when the sink moves."""
        return self._checkpoint_namespace

    def _prepare_recording_binding(self, recording: RecordingConfig) -> None:
        relative = Path(recording.output_dir)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Recording output_dir must be relative to the run checkpoint namespace")
        owner = self.recordings_root.resolve()
        output = self.recordings_root / relative
        root = output.resolve()
        if not root.is_relative_to(owner):
            raise ValueError(f"Recording output_dir escapes the run checkpoint namespace: {output}")
        # A plain alias can resolve into checkpoint staging or a reserved publication name.
        RecordingConfig.validate_output_dir(root.relative_to(owner).as_posix())
        scoped = run_directory(root, self.training_run.run_id)
        # Resolve the authored output alias, but keep the run and lane names
        # physical so the writer, replay index and recovery all use one path.
        if scoped.is_symlink():
            if not scoped.resolve().is_relative_to(root):
                raise ValueError(f"Scoped recording namespace escapes its recording root: {scoped}")
            raise ValueError(f"Scoped recording namespace was redirected: {scoped}")
        lane = scoped / f"lane-{recording.lane}"
        if lane.is_symlink():
            raise ValueError(f"Invalid recording lane directory: {lane}")
        sink_truncation.require_output_directory(lane)
        self._recording_output = root
        self._recording_locator = scoped.relative_to(owner)

    def _require_fresh_transfer_run(self) -> None:
        if self.transfer is not None and (
            self.rewind_to_sequence is not None
            or self.db_path.exists()
            or run_identity_path(self.db_path).exists()
            or os.path.lexists(transfer_report_path(self.db_path))
        ):
            raise ValueError("Policy transfer requires a new training run. Use an unused metrics database and omit --rewind-to-sequence.")

    def _stage_checkpoint_namespace(self) -> Path:
        """Select the namespace under the metrics lock without publishing the run."""
        # Another writer may have created a run between launch and lock acquisition.
        self._require_fresh_transfer_run()
        self.training_run = stage_training_run(self.db_path, world_roster=self.world_roster)
        namespace = self._checkpoint_namespace
        sink_truncation.require_checkpoint_namespace(self.checkpoint_dir, namespace)
        return namespace

    def _sink_envelope(self) -> dict[str, Any]:
        """Stamp which sink settings the admitted launch used."""
        envelope = self._level.run.envelope
        recording = envelope.recording
        return {
            "recording": None if recording is None else recording.model_dump(),
            "output_subdir": envelope.output_subdir,
        }

    @property
    def _event_directory(self) -> Path:
        return training_event_directory(self.db_path, run_id=self.training_run.run_id)

    def _select_resume_checkpoint(self) -> CheckpointRef | None:
        """Read the frontier and select the checkpoint under both writer locks."""
        self._metrics_identity = read_metrics_identity(self.db_path)
        self._frontier: CheckpointFrontier = read_checkpoint_frontier(self.db_path)
        if not self._checkpoint_namespace.is_dir() and self._frontier.sequence:
            self._refuse_missing_publication()
        run_id = self.training_run.run_id
        if self.rewind_to_sequence is not None:
            verified = select_rewind_checkpoint(self.checkpoint_dir.absolute(), run_id=run_id, sequence=self.rewind_to_sequence)
            require_device_profile(verified.device, process_device())
            return verified
        latest = select_latest_checkpoint(self.checkpoint_dir.absolute(), run_id=run_id)
        fact = self._frontier
        if fact.sequence and (latest is None or latest.sequence < fact.sequence):
            self._refuse_missing_publication()
        if latest is not None and latest.sequence == fact.sequence and latest.next_episode != fact.next_episode:
            raise ValueError(f"Checkpoint {latest.path} disagrees with the recorded frontier episode {fact.next_episode}")
        if latest is not None:
            # Under both writer locks and before any sink opens: a refused resume changes only lock files.
            require_device_profile(latest.device, process_device())
        return latest

    def _restored_budget_exhausted(self) -> bool:
        """Whether the restored boundary already ended the run on its environment-step budget.

        The same test the training loop applies before its next vector step: the budget is
        reached exactly, or the remaining budget cannot fit one indivisible step of every lane.
        """
        if self.max_environment_steps is None:
            return False
        assert self.population is not None
        may_step, shortfall = decide_live_agent_budget(
            completed=self.completed_live_agent_steps,
            live_agents=self.population.num_agents,
            budget=self.max_environment_steps,
        )
        if may_step:
            return False
        self.environment_step_budget_shortfall = shortfall
        self.environment_step_budget_reached = True
        return True

    def _refuse_missing_publication(self) -> NoReturn:
        fact = self._frontier
        expected = checkpoint_path(
            self.checkpoint_dir.absolute(), run_id=self.training_run.run_id, sequence=fact.sequence, next_episode=fact.next_episode
        )
        raise ValueError(
            f"Missing expected checkpoint {expected} for episode {fact.next_episode}. Restore that file and its digest; "
            "use rewind_to_sequence (or --rewind-to-sequence) to rewind a complete store. To start over, use a new output directory."
        )

    def _truncate_training_outputs(self, *, terminal_status: TrainingStatus | None, transfer_report: str | None) -> None:
        """Reopening a judged boundary changes nothing on a consistent tree.

        It still completes an interrupted publication: a linked checkpoint ahead
        of the DB frontier wins, and a missing terminal event is republished
        after the status is durable. Preflight every sink before changing any.
        """
        latest = self._resume_checkpoint
        run_id = self.training_run.run_id
        if latest is None:
            sequence, next_episode = 0, 0
        else:
            sequence, next_episode = latest.sequence, latest.next_episode
        namespace = self._checkpoint_namespace
        sink_truncation.require_checkpoint_namespace(self.checkpoint_dir, namespace)
        sink_truncation.require_output_directory(namespace)
        checkpoints, staging = plan_checkpoint_cleanup(namespace, sequence=sequence, rewind=self.rewind_to_sequence is not None)
        inspection = inspect_training_database(
            self.db_path, metrics_identity=self._metrics_identity, run_id=run_id, next_episode=next_episode
        )
        saved_roots = set(inspection.recording_roots)
        if latest is not None:
            assert self._last_native_checkpoint is not None
            locator = self._last_native_checkpoint["sink_envelope"]["recording_root"]
            if locator is not None:
                saved_roots.add(recording_root_locator(locator, context=str(latest.path)))
        recordings = sink_truncation.plan_recording_cleanup(namespace, saved_roots=saved_roots, next_episode=next_episode)
        frontier = CheckpointFrontier(sequence, next_episode)
        events, terminal_found = sink_truncation.event_files_to_truncate(
            self._event_directory,
            sequence=sequence,
            next_episode=next_episode,
            terminal_status=terminal_status,
        )
        if terminal_status is not None:
            self._repair_terminal_event = not terminal_found
            if (
                frontier == self._frontier
                and not (inspection.has_tail or inspection.unbound_index or recordings or checkpoints or events or staging)
                and inspection.status == terminal_status
                and terminal_found
            ):
                return
        elif self.on_outputs_preflight is not None:
            self.on_outputs_preflight()

        if transfer_report is not None:
            publish_transfer_report(self.db_path, self.training_run, transfer_report)
        publish_training_run(self.db_path, self.training_run)
        namespace.mkdir(parents=True, exist_ok=True)
        db = DemoDatabase.open_for_training(self.db_path, inspection=inspection)
        try:
            if self.rewind_to_sequence is not None:
                # Lower the frontier before unlinking. Do not cut rows while
                # any higher linked checkpoint can still be selected after a crash.
                db.acknowledge_rewind(frontier=frontier)
            if checkpoints:
                rewind_checkpoint_publications(namespace, paths=checkpoints)
            db.truncate_from(sequence=sequence, next_episode=next_episode)
            db.truncate_recordings_from(run_id=run_id, next_episode=next_episode)
            sink_truncation.truncate_recording_files(recordings)
            sink_truncation.truncate_events(events)
            if staging:
                clean_checkpoint_staging(namespace, paths=staging)
            if terminal_status is None:
                if self._recording_locator is not None:
                    saved_roots.add(self._recording_locator)
                db.bind_run_sink_envelope(self._sink_envelope(), recording_roots=saved_roots)
        except BaseException as error:
            try:
                db.close()
            except BaseException as close_error:
                _raise_with_secondary_failure(error, close_error)
            raise
        self.db = db

    def _open_training_outputs(self) -> None:
        """Start writing new events only if training will proceed."""
        self.tb_logger = TensorBoardLogger(log_dir=self._event_directory, flush_every=10, segment=self._committed_checkpoint_sequence or 0)
        discard_feed(self.db_path)
        if self._feed_request is not None:
            self._feed = TrainingFeed(
                self.db_path,
                run_id=self.training_run.run_id,
                level=self.level_name,
                world_ids=self.world_roster.world_ids,
                request=self._feed_request,
            )
        if self.on_outputs_admitted is not None:
            self.on_outputs_admitted()

    def _handle_shutdown(self, signum, frame):
        """Handle shutdown signal gracefully."""
        logger.info(f"Received signal {signum}, initiating graceful shutdown...")
        self.should_shutdown = True

    def _install_signal_handlers(self) -> None:
        # Only the main thread may own signals; under an orchestrator thread the orchestrator does.
        if threading.current_thread() is threading.main_thread():
            for number in (signal.SIGTERM, signal.SIGINT):
                self._previous_signal_handlers[number] = signal.signal(number, self._handle_shutdown)

    def _restore_signal_handlers(self) -> None:
        while self._previous_signal_handlers:
            number, previous = self._previous_signal_handlers.popitem()
            # None means the previous handler was installed from C; Python cannot reinstall it.
            if previous is not None and signal.getsignal(number) == self._handle_shutdown:
                signal.signal(number, previous)

    def _drain_recording(self) -> None:
        """Resolve the accepted recording set once, before final publication or close."""
        while self.recorder is not None and not self._recorder_drained:
            try:
                self.recorder.shutdown()
            except KeyboardInterrupt as interrupt:
                # The caller was interrupted while waiting. The writer still owns its outputs.
                if self._drain_interrupt is None:
                    self._drain_interrupt = interrupt
                continue
            except RecordingDrainError as error:
                self._drain_error = error
            self._recorder_drained = True

    def _cleanup(self) -> None:
        """Close the owned outputs in order and replay their terminal result."""
        with self._lifecycle_lock:
            if not self._closed:
                if self._feed is not None:
                    self._feed.close()
                self._drain_recording()
                errors: list[BaseException] = []
                if self._drain_error is not None:
                    errors.append(self._drain_error)
                if hasattr(self, "tb_logger"):
                    try:
                        self.tb_logger.close()
                    except BaseException as error:
                        errors.append(error)
                if self._terminal_status is not None and self._opportunity is not None:
                    self._settle_result(self._terminal_status)
                if hasattr(self, "db"):
                    try:
                        status = self._terminal_status
                        if status is None:
                            self.db.close()
                        else:
                            if errors:
                                status = "failed"
                            elif self._drain_interrupt is not None and status != "failed":
                                status = "interrupted"
                            if self._result is not None:
                                self.db.stage_training_receipt(self._settle_result)
                            self.db.close_training(status=status)
                    except BaseException as error:
                        errors.append(error)
                    confirmed_status = self.db.confirmed_training_status
                    if confirmed_status is not None and (hasattr(self, "tb_logger") or self._repair_terminal_event):
                        self._publish_confirmed_terminal(confirmed_status, errors=errors)
                if len(errors) == 1:
                    self._cleanup_error = errors[0]
                elif errors:
                    self._cleanup_error = BaseExceptionGroup("Runner cleanup failed", errors)
                if self._drain_interrupt is not None:
                    if self._cleanup_error is not None:
                        self._drain_interrupt.__cause__ = self._cleanup_error
                    self._cleanup_error = self._drain_interrupt
                if self._result is not None:
                    logger.info("Training receipt %s", json.dumps(self.result.to_dict(), sort_keys=True))
                self._closed = True
            if self._cleanup_error is not None:
                raise self._cleanup_error

    def _publish_confirmed_terminal(self, status: TrainingStatus, *, errors: list[BaseException]) -> None:
        if self.population is not None:
            try:
                self.population.runtime_registry.record_owned_terminal(status=status)
            except BaseException as error:
                errors.append(error)
        episode = self._last_owned_batch_episode
        try:
            terminal = TensorBoardLogger(log_dir=self._event_directory, flush_every=10, segment=self._committed_checkpoint_sequence or 0)
        except BaseException as error:
            errors.append(error)
            return
        try:
            terminal.log_owned_terminal(status=status, batch_episode=self.current_episode if episode is None else episode)
        except BaseException as error:
            errors.append(error)
        try:
            terminal.close()
        except BaseException as error:
            errors.append(error)

    def _cleanup_after_error(self, primary: BaseException) -> None:
        try:
            self._cleanup()
        except BaseException as cleanup_error:
            _raise_with_secondary_failure(primary, cleanup_error)

    def __enter__(self):
        """Enter context manager - return self for 'with' statement."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context manager - cleanup resources.

        Args:
            exc_type: Exception type if exception occurred
            exc_val: Exception value if exception occurred
            exc_tb: Exception traceback if exception occurred

        Returns:
            False to propagate exceptions (don't suppress)
        """
        if exc_val is None:
            self._cleanup()
        elif not self._closed:
            self._cleanup_after_error(exc_val)
        return False

    def _complete_training_episode(self) -> None:
        """Commit actual learner effects before granting the next ENV boundary."""
        population, runtime, curriculum, env = self.population, self.exploration, self.curriculum, self.env
        if population is None or runtime is None or curriculum is None or env is None:
            raise RuntimeError("Episode completion requires initialized training components")
        if not isinstance(curriculum, CompletionCurriculum):
            raise RuntimeError("Episode completion requires an owned completion curriculum")
        if self._completing_episode:
            raise RuntimeError("Episode completion already in progress")
        if self._pending_completion is not None and self._pending_completion != self.current_episode:
            raise RuntimeError("A different episode completion is pending")
        if self.boundary_work.get("stage") != "completed" or self.boundary_work["batch_episode"] != self.current_episode:
            self._pending_completion = self.current_episode
        self._completing_episode = True
        try:
            self._advance_completion(population, runtime, curriculum, env)
        finally:
            self._completing_episode = False

    def _advance_completion(
        self,
        population: VectorizedPopulation,
        runtime: ExplorationRuntime,
        curriculum: CompletionCurriculum,
        env: VectorizedHamletEnv,
    ) -> None:
        accepted = self.accepted_episode
        events = tuple(sorted(population.completed_outcomes, key=lambda event: event.outcome.agent_idx))
        if (
            self.boundary_work
            and self.boundary_work["batch_episode"] == self.current_episode
            and self.boundary_work["accepted"] is not accepted
        ):
            raise ValueError("Changed episode completion retry")
        if not events or accepted.batch_episode != self.current_episode:
            raise ValueError("Completion requires outcomes for the current episode")
        frozen = tuple(map(freeze_lane_outcome, events))
        content = tuple((item.payload.hex(), item.fingerprint) for item in frozen)
        participants = tuple(event.world_id for event in events)
        batch = accepted.batch_episode
        owners = (self, population, runtime, curriculum, env, self.boundary_authority)
        work = self.boundary_work
        if work and work["batch_episode"] != batch:
            if work["stage"] != "completed" or work["release"].next_batch_episode != batch:
                raise ValueError("Previous episode completion remains unresolved")
            work = {}
        if work:
            if work["completion_content"] != content or any(left is not right for left, right in zip(work["owners"], owners, strict=True)):
                raise ValueError("Changed episode completion retry")
        else:
            population.validate_episode_outcomes(events)
            # Snapshot final rows once, while every world's outcome and the VFS still refer to this episode.
            # A retry reuses this reading. Only a committed batch publishes it.
            endings = (
                WorldEnding(
                    event.world_id,
                    event.outcome.reason,
                    event.outcome.terminal,
                    event.outcome.survival_time,
                )
                for event in events
            )
            measurements = measure_episode(self._level, env, endings)
            validate_progress(self._level, measurements, events)
            curriculum_prepared = curriculum.prepare_episode_outcomes(events)
            with env.episode_close_preflight(), runtime.completion_preflight():
                bank_prepared = runtime.prepare_completion(
                    accepted=accepted,
                    boundary_key=batch,
                    completion_content=content,
                    outcomes=events,
                    participated_world_ids=participants,
                )
                close = env.prepare_episode_close(
                    accepted=accepted,
                    boundary_key=batch,
                    completion_content=content,
                    participated_world_ids=participants,
                    dispositions=bank_prepared.prepared_receipt,
                )
                behaviour = self._level.learner.behaviour
                work = {
                    "batch_episode": batch,
                    "completion_content": content,
                    "accepted": accepted,
                    "owners": owners,
                    "events": events,
                    "measurements": measurements,
                    "before_count": population.clock_ledger.completed_batch_episodes,
                    "before_epsilon": runtime.epsilon,
                    "after_epsilon": max(behaviour.end, runtime.epsilon * behaviour.decay),
                    "curriculum_prepared": curriculum_prepared,
                    "bank_prepared": bank_prepared,
                    "close": close,
                    "stage": "freeze",
                }
            self.boundary_work = work
        if work["stage"] == "freeze":
            env.freeze_episode_close(work["close"])
            work["stage"] = "curriculum_in_progress"
        if work["stage"] == "curriculum_in_progress":
            curriculum.commit_prepared_episode_outcomes(work["curriculum_prepared"])
            curriculum.validate_committed_episode_outcomes(
                prepared=work["curriculum_prepared"],
                identities=tuple((event.batch_episode, event.outcome.agent_idx) for event in events),
                outcomes=frozen,
            )
            work["stage"] = "curiosity_in_progress"
        if work["stage"] == "curiosity_in_progress":
            work["retirement"] = runtime.commit_completion(prepared=work["bank_prepared"])
            work["stage"] = "population_in_progress"
        if work["stage"] == "population_in_progress":
            population.commit_episode_outcomes(work["events"])
            if population.clock_ledger.completed_batch_episodes != work["before_count"] + 1:
                raise RuntimeError("Population did not commit exactly one completed batch")
            progress = population.batch_commit_progress
            if progress is None or progress["batch_episode"] != batch or progress["status"] != "completed":
                raise RuntimeError("Population completion remains unresolved")
            before = work["before_epsilon"]
            expected = work["after_epsilon"]
            if runtime.epsilon != expected or runtime.checkpoint_state()["cadence"]["last_committed"] != {
                "batch_episode": batch,
                "completion_content": content,
                "epsilon_before": before,
                "epsilon_after": expected,
            }:
                raise RuntimeError("Runtime cadence does not attest this completed batch")
            work["prior_selection"] = population.current_epsilons
            work["stage"] = "selection_in_progress"
        if work["stage"] == "selection_in_progress":
            expected_epsilons = torch.full_like(population.current_epsilons, runtime.epsilon)

            registry_target = float(torch.tensor(runtime.epsilon, dtype=expected_epsilons.dtype, device="cpu"))

            def selection_installed() -> bool:
                return torch.equal(population.current_epsilons, expected_epsilons) and all(
                    population.runtime_registry.get_epsilon(i) == registry_target for i in range(population.num_agents)
                )

            if population.current_epsilons is work["prior_selection"] or not selection_installed():
                population.sync_exploration_metrics()
            if not selection_installed():
                raise RuntimeError("Population selection inputs do not reflect committed epsilon")
            del work["prior_selection"]
            work["children"] = {}
            work["stage"] = "issuing_receipts"
        if work["stage"] == "issuing_receipts":
            payload = {"accepted": accepted, "boundary_key": batch, "completion_content": content}
            for name, owner in (
                ("curriculum_receipt", curriculum),
                ("exploration_receipt", runtime),
                ("population_commit_receipt", population),
                ("epsilon_install_receipt", runtime),
                ("selection_sync_receipt", runtime),
            ):
                if name not in work["children"]:
                    work["children"][name] = WorldReceiptIssuer(owner=owner).issue(kind=name, payload=payload)
            work["stage"] = "effects_verified"
        if work["stage"] == "effects_verified":
            work["closure"] = env.close_episode(work["close"], dispositions=work["retirement"])
            work["stage"] = "issuing_effects"
        if work["stage"] == "issuing_effects":
            work["effects"] = WorldReceiptIssuer(owner=self).issue(
                kind="boundary_effects",
                payload={
                    "batch_episode": batch,
                    "accepted_identity": accepted,
                    "completion_content": content,
                    "retirement_receipt": work["closure"].dispositions,
                    **work["children"],
                },
            )
            work["stage"] = "release_in_progress"
        if work["stage"] == "release_in_progress":
            work["release"] = self.boundary_authority.completed(closure=work["closure"], effects=work["effects"])
            work["stage"] = "install"
        if work["stage"] == "install":
            env.install_boundary_release(work["release"])
            self.boundary_release = work["release"]
            work["stage"] = "judge_declared_horizon"
        if work["stage"] == "judge_declared_horizon":
            # Judge this boundary once, before capturing it, even if the launch requests more episodes.
            declared = self._level.run.identity.episodes
            ledger = population.clock_ledger
            if ledger.completed_batch_episodes == declared:
                if any(event.outcome.reason == "budget" for event in events):
                    self._declared_horizon_verdict = {"status": "exempt"}
                elif ledger.optimizer_updates > 0:
                    self._declared_horizon_verdict = {"status": "passed"}
                else:
                    self._declared_horizon_verdict = {
                        "status": "failed",
                        "diagnosis": (
                            f"Training completed its declared {declared} episodes with zero optimizer updates: "
                            f"{population.zero_update_diagnosis()}. Declared at {self.run_config_origin}."
                        ),
                    }
            work["stage"] = "candidate"
        # Score the practice that just finished before choosing the next one. One save then holds the batch and both answers.
        if work["stage"] == "candidate":
            self._select_candidate(work)
            work["stage"] = "practice"
        if work["stage"] == "practice":
            self._advance_practice(work)
            work["stage"] = "capture"
        if work["stage"] == "capture":
            self._capture_native_boundary()
            if work["stage"] != "completed":
                raise RuntimeError("Runner boundary capture remains pending")

    def _select_candidate(self, work: dict[str, Any]) -> None:
        """Compare this batch's score with the kept model's. A retry installs the first answer again."""
        program, population = self._level.candidate_program, self.population
        if program is None:
            return
        assert population is not None
        if "candidate" not in work:
            reading = next(row for row in work["measurements"].readings if row.name == program.measure)
            score: float | None = None
            if reading.samples:
                score = float(reading.value)

            def capture() -> Weights:
                return {name: value.detach().to("cpu", copy=True) for name, value in population.q_network.state_dict().items()}

            work["candidate"] = self._candidates.accept(
                program,
                batch_episode=work["batch_episode"],
                stage=population.practice_stage,
                score=score,
                samples=reading.samples,
                optimizer_updates=population.clock_ledger.optimizer_updates,
                capture=capture,
            )
            failure = work["candidate"][1].failure
            if failure is not None:
                logger.warning("The candidate rule failed at batch %d, so the kept model stays: %s", work["batch_episode"], failure)
        self._candidates = work["candidate"][0]

    def _advance_practice(self, work: dict[str, Any]) -> None:
        """Add this batch's evidence and install the stage the next batch practises. A retry repeats neither."""
        program, population = self._level.practice_program, self.population
        if program is None:
            return
        assert population is not None and self._practice is not None
        if "practice" not in work:
            samples = tuple(event.progress_value for event in work["events"])
            work["practice"] = self._practice.accept(program, batch_episode=work["batch_episode"], samples=samples)
        state: PracticeState = work["practice"][0]
        previous, active = population.practice_stage, state.stage
        if active != previous:

            def remap(priority: torch.Tensor, collected_stage: torch.Tensor, max_priority: float) -> torch.Tensor:
                return program.remap_priorities(priority, collected_stage, max_priority=max_priority, active_stage=active)

            keep_reward_scale: bool | None = None
            if program.kept_scales is not None:
                keep_reward_scale = program.keeps_reward_scale(previous, active)
            population.apply_practice_change(
                active_stage=active,
                eligible=program.eligible_stages(active),
                priority_rule=None if program.priority_rule is None else remap,
                keep_reward_scale=keep_reward_scale,
            )
        self._practice = state

    def _install_practice(self) -> None:
        """Give the learner the stage this launch starts from."""
        if self._practice is not None:
            assert self.population is not None and self._level.practice_program is not None
            stage = self._practice.stage
            self.population.restore_practice(active_stage=stage, eligible=self._level.practice_program.eligible_stages(stage))

    def _practice_record(self, decision: PracticeDecision) -> dict[str, Any]:
        """The decision as the author can read it: what was practised, the evidence, the rule and what comes next."""
        program = self._level.practice_program
        assert program is not None
        outcome, rule = "hold", None
        if decision.transition is not None:
            outcome = "changed"
            rule = {"order": decision.transition.order, "when": decision.transition.when, "location": decision.transition.location}
        elif not decision.samples_added:
            outcome = "no_samples"
        return {
            "learner": self.level_name,
            "stage": program.stage_names[decision.stage],
            "next_stage": program.stage_names[decision.next_stage],
            "outcome": outcome,
            "rule": rule,
            "measure": self._level.settings.progress_measure,
            "samples_added": decision.samples_added,
            "window_count": decision.window_count,
            "window_sum": decision.window_sum,
            "batches_at_stage": decision.batches_at_stage,
            "samples_at_stage": decision.samples_at_stage,
        }

    def _candidate_record(self, state: CandidateState, decision: CandidateDecision) -> dict[str, Any]:
        """What this batch meant for the kept models. The scores come from episodes the learner trained on."""
        program = self._level.candidate_program
        assert program is not None

        def stage_name(stage: int) -> str | None:
            practice = self._level.practice_program
            return None if practice is None else practice.stage_names[stage]

        return {
            "learner": self.level_name,
            "evidence": "in_sample",
            "measure": program.measure,
            "stage": stage_name(decision.stage),
            "score": decision.score,
            "samples": decision.samples,
            "outcome": decision.outcome,
            "failure": decision.failure,
            "held": [{**entry.summary(), "stage": stage_name(entry.stage)} for entry in state.held],
        }

    @property
    def _last_native_checkpoint(self) -> dict[str, Any] | None:
        """Materialize the owned replay once at first inspection or publication."""
        checkpoint = self._retained_boundary
        if checkpoint is not None:
            population = checkpoint["population_state"]
            captured = population["replay_buffer"]
            if isinstance(captured, CapturedRows):
                population["replay_buffer"] = captured.materialize()
        return checkpoint

    def _capture_native_component_data(self, *, kind: str) -> dict[str, Any]:
        """Own boundary data before attestation; this alone grants no ENV authority.

        The native controller must add its authentic world snapshot and coherent
        outer RNG state before retaining or persisting a resumable artifact.
        """
        env, population, curriculum = self.env, self.population, self.curriculum
        if env is None or population is None or curriculum is None:
            raise RuntimeError("Native snapshot requires initialized training owners")
        phases = {"INITIAL": "bootstrap-ready", "COMPLETED": "released-completed"}
        if kind not in phases or env.world_phase != phases[kind]:
            raise ValueError("Native snapshot requires an actual INITIAL or COMPLETED boundary")
        release = self.boundary_release
        if release is None:
            raise ValueError("Native snapshot requires its installed boundary release")
        if kind == "INITIAL":
            mode = "initial"
        else:
            mode = "completed_boundary"
        population_state = population.capture_native_checkpoint_data(mode=mode, defer_rows=kind == "COMPLETED")
        curriculum_state = copy.deepcopy(curriculum.checkpoint_state())
        curriculum.validate_checkpoint_state(curriculum_state)
        persistent = copy.deepcopy(env.vfs_registry.persistent_state())
        env.vfs_registry.validate_persistent_state(persistent)
        completed = population_state["clock_ledger"]["completed_batch_episodes"]
        if release.next_batch_episode != completed:
            raise ValueError("Runner release and completed native population count disagree")
        return {
            "population_state": population_state,
            "curriculum_state": curriculum_state,
            "vfs_persistent_state": persistent,
            "agent_ids": copy.deepcopy(population.agent_ids),
            "episode": completed,
            "epsilon": population._get_current_epsilon_value(),
            "completed_live_agent_steps": self.completed_live_agent_steps,
            "declared_horizon_verdict": dict(self._declared_horizon_verdict),
            "practice_state": None if self._practice is None else self._practice.to_state(),
            "candidate_state": self._candidates.to_state(),
            "execution_profiles": copy.deepcopy(self._execution_profiles),
            "transfer_report_digest": self._transfer_report_digest,
        }

    def _capture_native_boundary(self) -> None:
        """Retain one fully owned lawful boundary, including its ambient RNG state."""
        if self.env is None or self.population is None or self.curriculum is None:
            raise RuntimeError("Native capture requires actual initialized owners")
        env, population = self.env, self.population
        if env.world_phase == "bootstrap-ready":
            kind = "INITIAL"
        else:
            kind = "COMPLETED"
        components = self._capture_native_component_data(kind=kind)
        cuts = self._captured.budget_cuts
        cut_digest = self._captured.budget_cut_digest
        if components["episode"] > self._captured.clocks.completed_batch_episodes and any(
            event.outcome.reason == "budget" for event in self.boundary_work["events"]
        ):
            assert self.max_environment_steps is not None
            cuts += 1
            cut_digest = record_budget_cut(cut_digest, batch_episode=components["episode"] - 1, requested_budget=self.max_environment_steps)
        captured = WorkBoundary(population.clock_ledger, population.replay_buffer.retained_transitions, cuts, cut_digest)
        components["training_evidence"] = self._reading(captured, "boundary", None).evidence()
        initial = None
        if kind == "INITIAL":
            native = components["population_state"]
            exploration = native["exploration_state"]
            state = dict(native, exploration_state=dict(exploration, bank=initial_receipt_state(exploration["bank"])))
            common = dict(
                semantic_execution_identity=env.semantic_execution_identity,
                bootstrap_first_batch=self.boundary_release.next_batch_episode,
                world_binding=env.world_ids,
            )
            readings = {
                "population": (population, state),
                "curriculum": (self.curriculum, components["curriculum_state"]),
                "exploration": (self.exploration, state["exploration_state"]),
                "network": (population.q_network, state["q_network"]),
                "optimizer": (population.optimizer, state["optimizer"]),
                "scheduler": (population if population.scheduler is None else population.scheduler, state["scheduler"]),
                "replay": (population.replay_buffer, state["replay_buffer"]),
                "selection": (self.exploration, state["exploration_state"]["selector"]),
            }
            children = {
                role: WorldReceiptIssuer(owner=owner).issue(kind="initial_owner", payload=dict(role=role, state=reading, **common))
                for role, (owner, reading) in readings.items()
            }
            proof = WorldReceiptIssuer(owner=self).issue(kind="initial_owners", payload=dict(children, **common))
            initial = self.boundary_authority.prepare_initial_snapshot(release=self.boundary_release, owners=proof)
        world = env.checkpoint_world_state(
            kind=kind, release=self.boundary_release, retained_binding_batches=env.accepted_binding_batches(), initial=initial
        )
        checkpoint: dict[str, Any] = {
            "version": CHECKPOINT_FORMAT_VERSION,
            "timestamp": time.time(),
            **components,
            "vfs_random_state": copy.deepcopy(world["vfs_random_context"]),
            "native_boundary": {"kind": kind, "world_state": world, "rng_state": self.native_rng.capture()},
            "run_identity": self._level.run.identity.model_dump(),
            "sink_envelope": {
                **self._sink_envelope(),
                "recording_root": None if self._recording_locator is None else self._recording_locator.as_posix(),
            },
        }

        # Unconditional. The old `if universe is not None:` skip meant a
        # checkpoint could be written with ZERO provenance keys, making every guard vacuous.
        attach_universe_metadata(checkpoint, self.compiled, self.level_name)
        attach_binding_degradations(checkpoint, self._level)
        self._stamp_capture(checkpoint)
        validate_demo_checkpoint_payload(checkpoint)
        validate_demo_checkpoint_runtime_fields(
            checkpoint,
            num_agents=population.num_agents,
        )

        validate_demo_native_boundary(checkpoint, cuda_devices=self.native_cuda_devices)
        self._captured = captured
        self._retained_boundary = checkpoint
        if self.boundary_work.get("stage") == "capture":
            self.boundary_work["stage"] = "completed"
            self._pending_completion = None
            self._commit_episode_to_sinks()

    def _stamp_capture(self, checkpoint: dict[str, Any]) -> None:
        stamp_checkpoint_boundary(
            checkpoint,
            run_id=self.training_run.run_id,
            checkpoint_sequence=0,
            save_reason="capture",
        )

    def save_checkpoint(self) -> None:
        """Publish the last lawful native boundary and return None. Pending completion refuses."""
        self._publish_checkpoint(save_reason="manual")

    def _publish_checkpoint(self, *, save_reason: SaveReason) -> None:
        self._write_checkpoint(save_reason=save_reason)

    def _write_checkpoint(self, *, save_reason: SaveReason) -> CheckpointRef:
        if self._pending_completion is not None:
            raise RuntimeError("Cannot publish a checkpoint while episode completion is pending")
        checkpoint = self._last_native_checkpoint
        if checkpoint is None:
            raise RuntimeError("No genuine native boundary has been captured")
        if not self._run_lock_held:
            raise RuntimeError("Checkpoint publication requires the run writer lock")
        if self.recorder is not None and not self._recorder_drained:
            self.recorder.flush_completed_episodes()
        self.tb_logger.close_segment()
        if self._declared_horizon_verdict["status"] == "failed" or (
            save_reason == "final"
            and (self.should_shutdown or self.environment_step_budget_reached or self.current_episode >= self.max_episodes)
        ):
            status = resolve_training_status(
                failed=self._declared_horizon_verdict["status"] == "failed",
                should_shutdown=self.should_shutdown,
                budget_reached=self.environment_step_budget_reached,
                episodes_reached=self.current_episode >= self.max_episodes,
            )
            evidence = self._reading(self._captured, self._stop_reason(status, self._captured), None).evidence()
            checkpoint = dict(checkpoint, training_evidence=evidence)
        published = publish_next_checkpoint(self.checkpoint_dir, checkpoint, run_id=self.training_run.run_id, save_reason=save_reason)
        self._published = self._captured
        self._published_checkpoint = published
        self._committed_checkpoint_sequence = published.sequence
        if save_reason == "final":
            self._final_checkpoint_episode = published.next_episode
        self.db.set_checkpoint_frontier(sequence=published.sequence, next_episode=published.next_episode)
        if self._feed is not None:
            self._feed.retain()
        self.tb_logger.begin_segment(published.sequence)
        logger.info("Checkpoint saved: %s", published.path)
        return published

    def _curiosity_descriptor(self, policy: ResolvedExplorationPolicy) -> WorldCuriosityDescriptor:
        level = self._level
        return WorldCuriosityDescriptor.from_policy(
            policy,
            world_ids=self.world_roster.world_ids,
            observation_dim=level.token_spec.total_dims,
            action_dim=level.action_metadata.total_actions,
            training_seed=level.run.identity.seed,
        )

    def load_checkpoint(self) -> int | None:
        """Restore the latest selected-run boundary and return its next episode, if present."""
        if self.env is None or self.population is None or self.curriculum is None or self.exploration is None:
            raise RuntimeError("Checkpoint load requires initialized env, population, and curriculum components.")

        population = self.population

        if self._run_lock_held:
            latest = self._resume_checkpoint
        else:
            latest = select_latest_checkpoint(self.checkpoint_dir.absolute(), run_id=self.training_run.run_id)
        transfer_digest = require_transfer_checkpoint(self.db_path, run_id=self.training_run.run_id, has_checkpoint=latest is not None)
        if latest is None:
            logger.info("No checkpoints found, starting a new training run")
            return None
        if self.transfer is not None:
            raise ValueError("Policy transfer requires a new training run and cannot resume a checkpoint.")

        logger.info("Loading checkpoint sequence %s from %s", latest.sequence, latest.path)
        observed, checkpoint = load_checkpoint_publication(latest.path, source_run_id=latest.run_id, requested_mode="learned_fresh_episode")
        if observed != latest:
            raise ValueError(f"Checkpoint changed before restore: {latest.path}")
        if checkpoint["transfer_report_digest"] != transfer_digest:
            raise ValueError("Missing or mismatched transfer report for the receiving checkpoint")
        self._require_recorded_seed(checkpoint)
        try:
            saved = WorldCuriosityDescriptor.from_dict(checkpoint["population_state"]["exploration_state"]["bank"]["descriptor"])
        except (KeyError, TypeError) as error:
            raise ValueError("malformed checkpoint curiosity ownership") from error
        saved_scope = saved.scope
        requested_scope = self.curiosity_bank.descriptor.scope
        if saved_scope != requested_scope:
            raise ValueError(
                f"Cannot resume with curiosity scope changed from {saved_scope} to {requested_scope}. "
                "A scope change requires a new run: fork into a new output directory and start fresh."
            )
        assert_checkpoint_identity(checkpoint, self.compiled, self.level_name)
        authorize_checkpoint_scope(
            checkpoint,
            run_id=latest.run_id,
            universe=self.compiled,
            level_name=self.level_name,
            descriptor=self.curiosity_bank.descriptor,
        )

        # Validate every outer and nested runtime-bound value before mutation.
        validate_demo_checkpoint_runtime_fields(
            checkpoint,
            num_agents=population.num_agents,
        )
        completed_live_agent_steps = checkpoint["completed_live_agent_steps"]
        if self.max_environment_steps is not None and completed_live_agent_steps > self.max_environment_steps:
            raise ValueError(
                "Checkpoint completed_live_agent_steps exceeds this run's environment-step budget: "
                f"checkpoint={completed_live_agent_steps}, budget={self.max_environment_steps}."
            )
        validate_demo_native_boundary(checkpoint, cuda_devices=self.native_cuda_devices)
        validate_demo_continuation_fields(checkpoint)
        practice: PracticeState | None = None
        if self._level.practice_program is not None:
            practice = PracticeState.from_state(
                self._level.practice_program, checkpoint["practice_state"], completed_batches=checkpoint["episode"]
            )
        candidates = CandidateState.from_state(
            checkpoint["candidate_state"],
            completed_batches=checkpoint["episode"],
            optimizer_updates=checkpoint["population_state"]["clock_ledger"]["optimizer_updates"],
        ).continued_under(candidate_rule_hash(self._level))
        self.boundary_release = _restore_training_boundary(
            checkpoint,
            population=population,
            boundary=self.boundary_authority,
            boundary_owner=self,
            world_roster=self.world_roster,
            native_rng=self.native_rng,
        )
        self._loaded_model = _LoadedModel(checkpoint=latest, optimizer_baseline=population.clock_ledger.optimizer_updates)
        population.agent_ids = checkpoint["agent_ids"]
        self.current_episode = latest.next_episode
        self.completed_live_agent_steps = completed_live_agent_steps
        self._declared_horizon_verdict = checkpoint["declared_horizon_verdict"]
        self._practice, self._candidates = practice, candidates
        self._execution_profiles = checkpoint["execution_profiles"]
        self._install_practice()
        self._transfer_report_digest = transfer_digest
        if self.max_environment_steps is not None:
            self.environment_step_budget_shortfall = self.max_environment_steps - completed_live_agent_steps
            self.environment_step_budget_reached = completed_live_agent_steps == self.max_environment_steps

        self._committed_checkpoint_sequence = latest.sequence
        self._stamp_capture(checkpoint)
        self._retained_boundary = checkpoint
        logger.info(f"Resumed from episode {self.current_episode}")
        return self.current_episode

    @property
    def result(self) -> TrainingResult:
        """The last launch, including a failed attempt once it reached an admitted boundary."""
        if self._result is None:
            raise RuntimeError("This runner has no settled launch result")
        return self._result

    def _remaining_opportunity(self) -> None:
        """Apply launch limits after accepting the actual restore and before mutating any outputs."""
        assert self.population is not None
        self._starting = self.population.clock_ledger
        if self._resume_checkpoint is not None:
            assert self._last_native_checkpoint is not None
            self._published_checkpoint = self._resume_checkpoint
            self._published = self._captured = WorkBoundary.from_checkpoint(self._last_native_checkpoint)
            self._interruptions = self._last_native_checkpoint["training_evidence"]["interruptions"]
            self._initial_budget_cuts = self._published.budget_cuts
        level = self._level
        limit = level.settings.episode.time_limit
        bounds = {
            v.id: v.bounds for v in self.compiled.declared_variables.declarations if v.scope in ("agent", "global") and v.bounds is not None
        }
        stops = level.terminal_program
        for index in stops.stops:
            if forced_by_bounds(stops.entries[index].predicate, bounds):
                limit = 1
                logger.info("Stop %s is guaranteed on the first tick", stops.entries[index].id)
                break
        budget = self.max_environment_steps
        if budget is not None:
            budget -= self._starting.eligible_transitions
        available = training_opportunity(
            level.learner,
            worlds=level.run.identity.worlds,
            episodes=max(0, self.max_episodes - self.current_episode),
            limit=limit,
            ticks=self._starting.vector_ticks,
            retained=self._published.replay_rows,
            budget=budget,
        )
        self._opportunity = available
        logger.log(
            logging.WARNING if available.limiting_factors and available.remaining_episodes else logging.INFO,
            "Remaining training opportunity at episode %d, tick %d, replay rows %d: %s",
            self.current_episode,
            self._starting.vector_ticks,
            self._published.replay_rows,
            json.dumps(asdict(available)),
        )

    def _stop_reason(self, status: str, boundary: WorkBoundary) -> StopReason:
        if status == "failed":
            return "zero_updates_at_horizon" if self._declared_horizon_verdict["status"] == "failed" else "failure"
        if status == "interrupted":
            return "shutdown"
        if self.max_episodes == 0:
            return "inspection"
        if self._starting.completed_batch_episodes >= self.max_episodes:
            return "episode_limit_already_reached"
        if self.environment_step_budget_reached:
            if boundary.clocks.eligible_transitions == self._starting.eligible_transitions:
                if self.max_environment_steps == self._starting.eligible_transitions:
                    return "budget_already_exhausted"
                if self._resume_checkpoint is not None:
                    assert self._last_native_checkpoint is not None
                    saved = self._last_native_checkpoint["training_evidence"]
                    if saved["requested_budget"] == self.max_environment_steps and saved["stop_reason"] in ("budget_cut", "budget_reached"):
                        return "budget_already_exhausted"
                return "no_fitting_tick"
            if boundary.budget_cuts > self._initial_budget_cuts:
                return "budget_cut"
            return "budget_reached"
        return "episode_limit"

    def _reading(self, boundary: WorkBoundary, reason: StopReason, ref: CheckpointRef | None) -> TrainingResult:
        assert self.population is not None and self._opportunity is not None
        retained = delta(boundary.clocks, self._starting)
        attempted = delta(self.population.clock_ledger, self._starting)
        learner = self._level.learner
        diagnosis = None
        if reason == "zero_updates_at_horizon":
            verdict = self._declared_horizon_verdict
            assert verdict["status"] == "failed"
            diagnosis = verdict["diagnosis"]
        elif not retained.optimizer_updates and reason not in ("inspection", "budget_already_exhausted", "episode_limit_already_reached"):
            problems = []
            if reason == "no_fitting_tick":
                problems.append(f"first whole vector tick needs {self._opportunity.first_tick_cost} live transitions")
            if reason in ("shutdown", "failure") and attempted != retained:
                problems.append("unpublished work discarded")
            if boundary.replay_rows < learner.replay.min_size:
                problems.append(f"replay warmup {boundary.replay_rows}/{learner.replay.min_size}")
                if self.population.replay_buffer.eligible_stages is not None:
                    problems.append("the replay eligibility rule may admit fewer of them")
            if (
                boundary.clocks.vector_ticks // learner.update.train_frequency
                == self._starting.vector_ticks // learner.update.train_frequency
            ):
                problems.append(f"no update opportunity at cadence {learner.update.train_frequency} vector ticks")
            if not problems and reason not in ("shutdown", "failure"):
                problems.append(self.population.zero_update_diagnosis())
            if not problems:
                problems.append("no update retained")
            diagnosis = ", ".join(problems)
        return TrainingResult(
            seed=self._level.run.identity.seed,
            declared_episodes=self.declared_run.episodes,
            requested_episodes=self.max_episodes,
            requested_budget=self.max_environment_steps,
            first_tick_cost=self._opportunity.first_tick_cost,
            starting_sequence=0 if self._resume_checkpoint is None else self._resume_checkpoint.sequence,
            starting=self._starting,
            attempted=attempted,
            retained=retained,
            lifetime=boundary.clocks,
            replay_rows=boundary.replay_rows,
            budget_cuts=boundary.budget_cuts,
            budget_cut_digest=boundary.budget_cut_digest,
            interruptions=self._interruptions + int(reason == "shutdown"),
            stop_reason=reason,
            diagnosis=diagnosis,
            run_id=self.training_run.run_id,
            level=self.level_name,
            checkpoint=checkpoint_description(ref),
            opportunity=self._opportunity,
        )

    def _settle_result(self, status: str) -> TrainingResult:
        result = self._reading(self._published, self._stop_reason(status, self._published), self._published_checkpoint)
        self._terminal_status = result.status
        self._result = result
        return result

    def _report_preflight(self) -> None:
        """Explain the selected launch before opening any writable run resource."""
        declared = execution_summary(self.resolved_launch.compiled, self.level_name)
        logger.info("Training preflight for %s\n%s", self.level_name, "\n".join(execution_lines(declared)))
        run = self._level.run.identity
        upper = self.max_episodes * run.worlds * self._level.settings.episode.time_limit
        if self.max_environment_steps is not None:
            upper = min(upper, self.max_environment_steps)
            logger.info("Live transition budget %d", self.max_environment_steps)
        logger.info(
            "Effective seed %d (%s, declared %d), stop after %d %s (%s, declared %d). "
            "At most %d live transitions from the start of the run. Run %s, resume %s.",
            run.seed,
            "seed override" if "seed" in self.launch_overrides else "declaration",
            self.declared_run.seed,
            self.max_episodes,
            "episode" if self.max_episodes == 1 else "episodes",
            "episode override" if "max_episodes" in self.launch_overrides else "declaration",
            self.declared_run.episodes,
            upper,
            self._level.run_hash,
            self.compiled.resume_hash_for_level(self.level_name)[:16],
        )
        for issue in level_advisories(self.compiled, self._level, self.compiled.source_map, episodes=self.max_episodes):
            logger.log(logging.WARNING if issue.severity is DiagnosticSeverity.WARNING else logging.INFO, "%s", issue.format())
        # The whole launch counts together. The environment repeats its own share when it is built.
        device = process_device()
        policy = self.compiled.exploration_policy_for_level(self.level_name)
        needs = (
            *world_storage(self.compiled, self._level, worlds=run.worlds),
            *learner_storage(self._level, policy, worlds=run.worlds, transitions=upper, device=device),
        )
        require_storage(self.compiled, self.level_name, needs, device)

    def _note_failure(self, error: BaseException) -> None:
        """Add the run, the batch and the save that a resume would use to an error that stops this launch."""
        batch, ref = self.current_episode, self._published_checkpoint
        transitions = f" transitions={self._published.clocks.eligible_transitions}"
        if ref is None and self._resume_checkpoint is not None:
            # The selected save was not restored, so this launch has no counters of its own yet.
            ref, transitions = self._resume_checkpoint, ""
            batch = ref.next_episode
        if ref is not None:
            save = f"{ref.path} sequence={ref.sequence}{transitions}"
        elif self._resume_selected:
            save = f"none{transitions}"
        else:
            save = "not selected (the saves of this run could not be read or did not match it)"
        error.add_note(
            f"run={self.training_run.run_id} experiment={self.compiled.metadata.config_hash} level={self.level_name} "
            f"batch={batch} safe save={save}"
        )

    def run(self):
        """Own the training outputs until the run has a durable termination outcome."""
        with self._lifecycle_lock:
            if self._pending_completion is not None or self._completing_episode:
                raise RuntimeError("Cannot restart training while episode completion is pending")
            if self._closed:
                raise RuntimeError("Cannot start a closed demo runner")
            self._report_preflight()
            self._install_signal_handlers()
            try:
                with run_writer_lock(self.db_path, checkpoint_namespace=self._stage_checkpoint_namespace):
                    self._run_lock_held = True
                    try:
                        self._resume_checkpoint = self._select_resume_checkpoint()
                        self._resume_selected = True
                        self._run_training()
                        verdict = self._declared_horizon_verdict
                        if verdict["status"] == "failed":
                            raise RuntimeError(verdict["diagnosis"])
                        if self._terminal_status is None:
                            self._terminal_status = resolve_training_status(
                                failed=False,
                                should_shutdown=self.should_shutdown,
                                budget_reached=self.environment_step_budget_reached,
                                episodes_reached=self.current_episode >= self.max_episodes,
                            )
                    except BaseException as error:
                        self._note_failure(error)
                        if isinstance(error, KeyboardInterrupt):
                            self._terminal_status = "interrupted"
                        else:
                            self._terminal_status = "failed"
                        self._cleanup_after_error(error)
                        raise
                    else:
                        try:
                            self._cleanup()
                        except BaseException as error:
                            # A failed recording can surface here, after training itself finished.
                            self._note_failure(error)
                            raise
            finally:
                self._run_lock_held = False
                self._restore_signal_handlers()

    def _episode_rewards(
        self, prefix: _EpisodePrefix, *, lane: int, event: LaneOutcome | None
    ) -> tuple[float, float, float, float, float, float]:
        if event is not None:
            return (
                event.reward_total,
                event.reward_extrinsic,
                event.reward_intrinsic,
                event.reward_shaping,
                event.reward_adjustment,
                event.reward_composition,
            )
        assert self.population is not None
        total, extrinsic, intrinsic, shaping, adjustment = self.population.episode_reward_prefix(
            lane=lane, steps=int(prefix.step_counts[lane].item())
        )
        return total, extrinsic, intrinsic, shaping, adjustment, derive_composition(total, extrinsic, intrinsic, shaping, adjustment)

    def _publish_owned_episode(
        self,
        prefix: _EpisodePrefix,
        *,
        endings: tuple[EpisodeCompletion | LaneEnding, ...],
        outcomes: tuple[LaneOutcome, ...],
        before: ClockLedger,
        world_ids: tuple[str, ...],
        world_episode_seqs: tuple[int, ...],
        curriculum_stages: tuple[int, ...],
        epsilon: float,
    ) -> None:
        assert self.population is not None and self.env is not None
        clocks = prefix.clocks
        deltas = delta(clocks, before)
        if deltas.completed_batch_episodes != 1:
            raise ValueError("An owned episode requires a complete batch boundary")
        if (deltas.vector_ticks, deltas.eligible_transitions) != (prefix.vector_steps, prefix.live_transitions):
            raise ValueError("Population clocks disagree with the confirmed episode prefix")
        by_lane = {event.outcome.agent_idx: event for event in outcomes}
        lanes = []
        for ending in endings:
            lane = ending.agent_idx
            agent_id = self.population.agent_ids[lane]
            world_id, world_seq = world_ids[lane], world_episode_seqs[lane]
            event = by_lane.get(lane)
            native_completion = prefix.completions[lane] is not None
            if native_completion != (event is not None):
                raise ValueError("Native outcome custody disagrees with the confirmed episode prefix")
            if event is not None:
                if event.outcome.terminal != ending.terminal:
                    raise ValueError("Native terminal disagrees with the confirmed episode prefix")
                if (event.batch_episode, event.world_id, event.world_episode_seq, event.outcome.reason, event.outcome.survival_time) != (
                    self.current_episode,
                    world_id,
                    world_seq,
                    ending.reason,
                    ending.survival_time,
                ):
                    raise ValueError("Native outcome disagrees with the confirmed episode prefix")
            rewards = self._episode_rewards(prefix, lane=lane, event=event)
            if prefix.survival_by_agent.get(agent_id) != ending.survival_time:
                raise ValueError("Runtime registry survival disagrees with the confirmed episode prefix")
            lanes.append(
                OwnedSinkLane(
                    lane_index=lane,
                    agent_id=agent_id,
                    world_id=world_id,
                    world_episode_seq=world_seq,
                    live_transitions=ending.survival_time,
                    native_completion=native_completion,
                    completion_reason=ending.reason,
                    terminal_id=ending.terminal,
                    events=self.env.events_for_lane(lane, steps=ending.survival_time),
                    total_reward=rewards[0],
                    extrinsic_reward=rewards[1],
                    intrinsic_reward=rewards[2],
                    shaping_reward=rewards[3],
                    adjustment_reward=rewards[4],
                    composition_reward=rewards[5],
                    # This world's own last eligible scale, never a population reading.
                    runtime_intrinsic_scale=float(prefix.intrinsic_scales[lane].item()) if ending.survival_time else None,
                )
            )
        loaded_run_id: str | None = None
        loaded_sequence: int | None = None
        loaded_model_age: int | None = None
        if self._loaded_model is not None:
            loaded_run_id = self._loaded_model.checkpoint.run_id
            loaded_sequence = self._loaded_model.checkpoint.sequence
            loaded_model_age = clocks.optimizer_updates - self._loaded_model.optimizer_baseline
        td_update: int | None = None
        td_error: float | None = None
        if prefix.td_observation is not None:
            td_update, td_error = prefix.td_observation
        if self.boundary_work["batch_episode"] != self.current_episode:
            raise ValueError("Measurement snapshot belongs to a different batch episode")
        measurements = self.boundary_work["measurements"]
        practice_record: dict[str, Any] | None = None
        if "practice" in self.boundary_work:
            practice_record = self._practice_record(self.boundary_work["practice"][1])
        candidate_record: dict[str, Any] | None = None
        if "candidate" in self.boundary_work:
            candidate_record = self._candidate_record(*self.boundary_work["candidate"])
        batch = OwnedSinkBatch(
            batch_episode=self.current_episode,
            measurements=measurements,
            clocks=deltas,
            lanes=tuple(lanes),
            curiosity={**self.curiosity_bank.policy.ownership_telemetry(), **self.curiosity_bank.state_lineage()},
            committed_checkpoint_sequence=self._committed_checkpoint_sequence,
            loaded_model_run_id=loaded_run_id,
            loaded_checkpoint_sequence=loaded_sequence,
            loaded_model_age_optimizer_updates=loaded_model_age,
            td_optimizer_update=td_update,
            mean_absolute_td_error=td_error,
            practice=practice_record,
            candidate=candidate_record,
        )

        # Each recipient gets one attempt, even if an earlier one raises after publishing.
        self._last_owned_batch_episode = batch.batch_episode
        failures: list[BaseException] = []

        episode_metrics = None
        if batch.lanes[0].lane_index == 0:
            episode_metrics = tuple(
                OwnedEpisodeDisplay(
                    agent_id=lane.agent_id,
                    curriculum_stage=curriculum_stages[lane.lane_index],
                    epsilon=epsilon,
                    intrinsic_weight=float(prefix.intrinsic_scales[lane.lane_index].item()),
                )
                for lane in batch.lanes
            )

        def record_tensorboard(value: OwnedSinkBatch) -> None:
            self.tb_logger.log_owned_batch(value, episode_metrics=episode_metrics)

        def record_registry(value: OwnedSinkBatch) -> None:
            assert self.population is not None
            self.population.runtime_registry.record_owned_batch(value, survival_by_agent=prefix.survival_by_agent)

        def record_telemetry(value: OwnedSinkBatch) -> None:
            self._publish_episode_telemetry(prefix, participating=tuple(lane.lane_index for lane in value.lanes))

        for publish in (self.db.insert_owned_batch, record_tensorboard, record_registry, record_telemetry):
            try:
                publish(batch)
            except BaseException as error:
                failures.append(error)
        if len(failures) > 1:
            _raise_with_secondary_failure(failures[0], BaseExceptionGroup("Other owned batch sink failures", failures[1:]))
        if failures:
            raise failures[0]

    def _publish_episode_telemetry(self, prefix: _EpisodePrefix, *, participating: tuple[int, ...]) -> None:
        """Publish the BAC telemetry and the offer counts the prefix saw."""
        assert self.population is not None
        lanes = torch.zeros(self.population.num_agents, dtype=torch.bool)
        lanes[list(participating)] = True
        scalars = episode_scalars(prefix.telemetry, prefix.drive, participating_lanes=lanes)
        for event in prefix.native_outcomes:
            agent_id = self.population.agent_ids[event.outcome.agent_idx]
            # The softmax entropy of the policy's Q at the lane's last eligible predecessor.
            scalars.by_episode[f"{agent_id}/Episode/Normalised_Score_Entropy"] = event.policy_entropy
        self._last_offer_counts = prefix.interactions.read()
        for agent_id, offers in zip(self.population.agent_ids, self._last_offer_counts, strict=True):
            for offer, counts in offers.items():
                scalars.by_episode[f"{agent_id}/Interruptions/{offer}"] = counts.interruptions
                scalars.by_episode[f"{agent_id}/Completions/{offer}"] = counts.completions
        self._last_episode_scalars = scalars
        # `episode_scalars` is the single read and these tag names stay stable, so a second sink is additive.
        self.tb_logger.log_episode_telemetry(
            scalars=scalars,
            episode=self.current_episode,
            optimizer_updates=prefix.clocks.optimizer_updates,
            predictor_minibatches=prefix.clocks.predictor_consumed_minibatches,
        )

    def _lane_rewards(self, prefix: _EpisodePrefix, lane: int) -> tuple[float, float, float, float, float, float]:
        event = next((outcome for outcome in prefix.native_outcomes if outcome.outcome.agent_idx == lane), None)
        return self._episode_rewards(prefix, lane=lane, event=event)

    def _publish_observed_episode(
        self,
        completion: EpisodeCompletion | LaneEnding | None,
        prefix: _EpisodePrefix,
        *,
        recorded: EpisodeCompletion | LaneEnding | None,
        curriculum_stages: tuple[int, ...],
        epsilon: float,
        affordance_layout: dict[str, RecordedPosition],
        affordance_transitions: dict[str, dict[str, int]],
        observation_schema_hash: str,
    ) -> None:
        """Publish lane 0's metrics row and the recorded lane's recording marker.

        ``completion`` is lane 0's ending (the ``episodes`` row); ``recorded`` is the ending of the
        run's declared recording lane. Either is None when that lane has nothing to publish.
        """
        assert self.env is not None
        if recorded is not None and recorded.reason == "failure":
            raise ValueError("A failed attempt cannot publish a recording")
        if completion is not None and completion.reason == "failure":
            raise ValueError("A failed attempt cannot publish episode metrics")
        timestamp = time.time()
        metrics_error: BaseException | None = None
        try:
            if completion is not None:
                self._insert_metrics_row(
                    completion,
                    prefix,
                    timestamp=timestamp,
                    curriculum_stage=curriculum_stages[0],
                    epsilon=epsilon,
                    affordance_transitions=affordance_transitions,
                    observation_schema_hash=observation_schema_hash,
                )
        except BaseException as error:
            metrics_error = error

        # Resolve the recording marker even if the independent metrics write failed.
        try:
            if self.recorder is not None and recorded is not None:
                lane = self.recorder.lane
                reward, extrinsic, intrinsic, shaping, adjustment, composition = self._lane_rewards(prefix, lane)
                measurements = None
                if self.boundary_work.get("batch_episode") == self.current_episode:
                    measurements = self.boundary_work["measurements"]
                self.recorder.finish_episode(
                    EpisodeMetadata(
                        episode_id=self.current_episode,
                        live_transitions=recorded.survival_time,
                        world_id=self.env.world_ids[lane],
                        world_episode_seq=self.env.accepted_episode_seqs[self.env.world_ids[lane]],
                        measurements=None if measurements is None else measurements.for_lane(lane),
                        completion_reason=recorded.reason,
                        terminal_id=recorded.terminal,
                        total_reward=reward,
                        extrinsic_reward=extrinsic,
                        intrinsic_reward=intrinsic,
                        shaping_reward=shaping,
                        adjustment_reward=adjustment,
                        composition_reward=composition,
                        curriculum_stage=curriculum_stages[lane],
                        epsilon=epsilon,
                        intrinsic_weight=float(prefix.intrinsic_scales[lane].item()),
                        timestamp=timestamp,
                        affordance_layout=affordance_layout,
                        substrate=self._level.substrate.describe(),
                        state_names=self.env.vfs_registry.agent_state_names,
                        state_bounds=tuple(
                            self.env.vfs_registry.variables[name].bounds for name in self.env.vfs_registry.agent_state_names
                        ),
                        affordance_visits=prefix.affordance_visits,
                        custom_action_uses=prefix.custom_action_uses,
                    )
                )
        except BaseException as recording_error:
            if metrics_error is not None:
                _raise_with_secondary_failure(metrics_error, recording_error)
            raise
        if metrics_error is not None:
            raise metrics_error

    def _insert_metrics_row(
        self,
        completion: EpisodeCompletion | LaneEnding,
        prefix: _EpisodePrefix,
        *,
        timestamp: float,
        curriculum_stage: int,
        epsilon: float,
        affordance_transitions: dict[str, dict[str, int]],
        observation_schema_hash: str,
    ) -> None:
        """Lane 0's ``episodes`` row and affordance transitions."""
        if completion.reason == "failure":
            raise ValueError("A failed attempt cannot publish episode metrics")
        reward, extrinsic, intrinsic, shaping, adjustment, composition = self._lane_rewards(prefix, 0)
        intrinsic_weight = float(prefix.intrinsic_scales[0].item())
        self.db.insert_episode(
            episode_id=self.current_episode,
            timestamp=timestamp,
            live_transitions=completion.survival_time,
            batch_episode_steps=prefix.vector_steps,
            live_agent_transitions=prefix.live_transitions,
            completion_reason=completion.reason,
            terminal_id=completion.terminal,
            total_reward=reward,
            extrinsic_reward=extrinsic,
            intrinsic_reward=intrinsic,
            shaping_reward=shaping,
            adjustment_reward=adjustment,
            composition_reward=composition,
            intrinsic_weight=intrinsic_weight,
            curriculum_stage=curriculum_stage,
            epsilon=epsilon,
            observation_schema_hash=observation_schema_hash,
        )
        if affordance_transitions:
            self.db.insert_affordance_visits(episode_id=self.current_episode, transitions=affordance_transitions)

    def _commit_episode_to_sinks(self) -> None:
        """Accept the open attempt and release its buffered events, once its batch boundary is captured.

        A retry repeats both. Neither can change an attempt that is already accepted.
        """
        attempt = self._open_attempt
        if attempt is not None:
            self.db.accept_attempt(attempt_id=attempt.attempt_id, ticks=self._captured.clocks.vector_ticks - attempt.entry_ticks)
            self._open_attempt = None
            if self._feed is not None:
                self._feed.accept()
        if self.tb_logger.episode_open:
            self.tb_logger.commit_episode()

    def _withdraw_open_attempt(self, *, reason: Literal["shutdown", "failure"], ticks: int) -> None:
        """Withdraw the attempt being played unless its batch boundary is already captured."""
        attempt = self._open_attempt
        if attempt is None or self._captured.clocks.completed_batch_episodes > attempt.batch_episode:
            return
        self.db.withdraw_attempt(attempt_id=attempt.attempt_id, ticks=ticks, reason=reason)
        self._open_attempt = None
        if self._feed is not None:
            self._feed.withdraw(reason)

    def _report_failed_episode(
        self,
        prefix: _EpisodePrefix,
        *,
        open_lane_reason: Literal["shutdown", "failure"],
        publication_started: bool,
        owned_attempted: bool,
        before: ClockLedger,
        world_ids: tuple[str, ...],
        world_episode_seqs: tuple[int, ...],
        curriculum_stages: tuple[int, ...],
        epsilon: float,
        affordance_layout: dict[str, RecordedPosition],
        observation_schema_hash: str,
    ) -> None:
        """Keep confirmed lane endings for diagnosis. Only a released batch can reach public sinks."""
        endings = []
        for lane, steps in enumerate(prefix.step_counts.tolist()):
            completion = prefix.completions[lane]
            reason: CompletionReason
            if completion is None:
                if not steps:
                    continue
                reason = open_lane_reason
                survival_time = steps
                observation = prefix.observations[lane]
                state = prefix.state[lane]
            else:
                reason = completion.reason
                survival_time = completion.survival_time
                observation = completion.final_observation
                state = completion.final_state
            endings.append(
                LaneEnding(
                    batch_episode=self.current_episode,
                    agent_idx=lane,
                    world_id=world_ids[lane],
                    world_episode_seq=world_episode_seqs[lane],
                    reason=reason,
                    survival_time=survival_time,
                    final_observation=observation.detach().to(device="cpu", copy=True),
                    final_state=state.detach().to(device="cpu", copy=True),
                    terminal=completion.terminal if completion is not None else None,
                )
            )
        self.episode_termination = tuple(endings)
        if self._captured.clocks.completed_batch_episodes == before.completed_batch_episodes:
            return
        # A completed boundary can lose its observer acknowledgement. Complete any
        # pending publication once, without masking the original error.
        self._commit_episode_to_sinks()
        owned_error: BaseException | None = None
        if not owned_attempted:
            try:
                self._publish_owned_episode(
                    prefix,
                    endings=self.episode_termination,
                    outcomes=prefix.native_outcomes,
                    before=before,
                    world_ids=world_ids,
                    world_episode_seqs=world_episode_seqs,
                    curriculum_stages=curriculum_stages,
                    epsilon=epsilon,
                )
            except BaseException as error:
                owned_error = error
        try:
            by_lane = {ending.agent_idx: ending for ending in endings}
            recorded: EpisodeCompletion | LaneEnding | None = None
            if self.recorder is not None and self.recorder.lane in by_lane:
                recorded = by_lane[self.recorder.lane]
            if not publication_started and (0 in by_lane or recorded is not None):
                self._publish_observed_episode(
                    by_lane.get(0),
                    prefix,
                    recorded=recorded,
                    curriculum_stages=curriculum_stages,
                    epsilon=epsilon,
                    affordance_layout=affordance_layout,
                    affordance_transitions={},
                    observation_schema_hash=observation_schema_hash,
                )
        except BaseException as error:
            if owned_error is not None:
                _raise_with_secondary_failure(owned_error, error)
            raise
        if owned_error is not None:
            raise owned_error

    def _run_training(self):
        # Seed only the admitted writer and before constructing runtime objects.
        level = self._level
        run = level.run
        seed_all(run.identity.seed)
        launch_overrides = self._launch_overrides_record()
        logger.info(f"Starting demo runner: {self.max_episodes} episodes")
        logger.info(f"Database: {self.db_path}")
        logger.info(f"Checkpoints: {self.checkpoint_dir}")

        # Initialize training components
        device = process_device()
        # Read on the thread that trains. A restored save replaces this with the profiles it records.
        profile = current_profile(device)
        self._execution_profiles = [{"from_episode": 0, "profile": profile}]

        settings = level.settings
        episode_time_limit = settings.episode.time_limit
        num_agents = run.identity.worlds

        # Create environment from compiled universe
        self.env = VectorizedHamletEnv.from_universe(
            self.compiled,
            level_name=self.level_name,
            num_agents=num_agents,
            device=device,
            world_roster=self.world_roster,
            training_seed=run.identity.seed,
            lane_world_ids=self.world_roster.world_ids,
        )

        # Dimensions sourced from compiled metadata
        obs_dim = level.token_spec.total_dims
        action_dim = level.action_metadata.total_actions

        # Own the completion clock for this population.
        self.curriculum = build_curriculum()

        # Resolved authoring selects the provider family and curiosity scope.
        # Retain the actual BANK owner, distinct from its runtime facade.
        def curiosity_issuer(bank: Any) -> WorldReceiptIssuer:
            self.curiosity_bank = bank
            return WorldReceiptIssuer(owner=bank)

        def validate_committed_batch(*, batch_episode: int, outcomes: tuple[Any, ...]) -> None:
            if self.population is None:
                raise RuntimeError("Exploration requires its constructed population owner")
            self.population.validate_committed_batch(batch_episode=batch_episode, outcomes=outcomes)

        def validate_parent_cadence(*, cadence: Any, mode: str, accepted: Any, parent_restore: Any) -> None:
            if self.population is None:
                raise RuntimeError("Exploration requires its constructed population owner")
            self.population.validate_parent_cadence(cadence=cadence, mode=mode, accepted=accepted, parent_restore=parent_restore)

        policy = self.compiled.exploration_policy_for_level(self.level_name)
        descriptor = self._curiosity_descriptor(policy)
        self.exploration = build_exploration(
            policy=policy,
            descriptor=descriptor,
            device=device,
            validate_accepted_episode=self.env.validate_accepted_episode,
            issuer_factory=curiosity_issuer,
            report_allocation=lambda estimate: logger.info("Curiosity allocation estimate: %r", estimate),
            validate_committed_batch=validate_committed_batch,
            validate_parent_cadence=validate_parent_cadence,
        )

        # Create agent IDs
        agent_ids = [f"agent_{i}" for i in range(num_agents)]

        self.population = VectorizedPopulation.for_training(
            env=self.env,
            curriculum=self.curriculum,
            exploration=self.exploration,
            agent_ids=agent_ids,
            device=device,
            obs_dim=obs_dim,
            action_dim=action_dim,
            learner_config=level.learner,
            run_config=run,
            brain_config=level.brain,
            current_vector_tick=0,
        )

        self.curriculum.initialize_population(num_agents)

        # Bind authentic live owners after POP has installed its ENV runtime hook.
        # BANK owns curiosity; the facade owns selection and global exploration.
        self.boundary_authority = self.env.bind_boundary_authority(
            owner=self,
            role_owners={
                "population": self.population,
                "curiosity": self.curiosity_bank,
                "curriculum": self.curriculum,
                "exploration": self.exploration,
                "network": self.population.q_network,
                "optimizer": self.population.optimizer,
                "scheduler": self.population if self.population.scheduler is None else self.population.scheduler,
                "replay": self.population.replay_buffer,
                "selection": self.exploration,
            },
        )
        self.boundary_release = None
        cuda_index = device.index
        if device.type == "cuda" and cuda_index is None:
            raise ValueError("Native runner continuation requires an indexed CUDA device")
        self.native_cuda_devices: tuple[int, ...]
        if cuda_index is None:
            self.native_cuda_devices = ()
        else:
            self.native_cuda_devices = (cuda_index,)
        self.native_rng = NativeRNGState(cuda_devices=self.native_cuda_devices)
        self._retained_boundary = None

        loaded_episode = self.load_checkpoint()
        self._remaining_opportunity()
        terminal_status: TrainingStatus | None = None
        if self._declared_horizon_verdict["status"] == "failed":
            terminal_status = "failed"
        elif loaded_episode is not None and (loaded_episode >= self.max_episodes or self._restored_budget_exhausted()):
            terminal_status = "completed"
            if self._stop_reason(terminal_status, self._published) == "no_fitting_tick":
                terminal_status = "no_work"
        if terminal_status is not None:
            self._truncate_training_outputs(terminal_status=terminal_status, transfer_report=None)
            self._terminal_status = terminal_status
            self._last_owned_batch_episode = max(0, self.current_episode - 1)
            return
        recording_cfg = run.envelope.recording
        if recording_cfg is not None:
            self._prepare_recording_binding(recording_cfg)
        transfer_report = None
        transfer_summary = ""
        if loaded_episode is None:
            self._install_practice()
            # Receiving checkpoint controllers must remain fresh-bound during
            # restore. Bootstrap only after establishing this is a fresh run.
            self.boundary_release = self.boundary_authority.bootstrap()
            self.env.install_boundary_release(self.boundary_release)
            if self.transfer is not None:
                transfer = self.transfer.install(self.population)
                transfer_report = transfer.encode()
                report_path = transfer_report_path(self.db_path)
                transfer_summary = f"{report_path}\n{transfer.describe(full=str(report_path))}"
                self._transfer_report_digest = canonical_hash(json.loads(transfer_report))
            self.population.sync_exploration_metrics()
            self._capture_native_boundary()

        # Prepare the telemetry before admitting any outputs.
        self.hparams = {
            **effective_training_hparams(level, policy),
            "schema_version": HPARAMS_SCHEMA_VERSION,
            **{
                key: digest if digest is not None else "absent"
                for key, digest in self.compiled.resume_family_hashes_for_level(self.level_name).items()
            },
            "grid_cells": self.compiled.level_summary(self.level_name).grid_cells,
            "partial_observability": settings.active_vision != "global",
            "vision_range": settings.vision_range,
            "enable_temporal": settings.active_temporal,
            "observation_schema_hash": level.observation_schema_hash,
        }
        effective_telemetry = encode_effective_telemetry(level, policy, level_name=self.level_name, hparams=self.hparams)
        self._truncate_training_outputs(terminal_status=None, transfer_report=transfer_report)
        self._open_training_outputs()
        if transfer_report is not None:
            # An interrupted first episode must resume the installed policy.
            if self.max_episodes == 0:
                self._publish_checkpoint(save_reason="final")
            else:
                self.save_checkpoint()
            # The training log opens after the plan was printed, so this is where that file says what changed.
            logger.info("Transfer report: %s", transfer_summary)

        # Initialize episode recorder if enabled.
        if self._recording_output is not None:
            assert recording_cfg is not None
            from townlet.recording.recorder import EpisodeRecorder

            self.recorder = EpisodeRecorder(
                run_id=self.training_run.run_id,
                lane=recording_cfg.lane,
                config=recording_cfg,
                output_dir=self._recording_output,
                locator_root=self.recordings_root,
                database=self.db,
                curriculum=self.curriculum,
            )
            logger.info("Episode recording enabled: %s", self.recorder.output_dir)
        else:
            logger.info("Episode recording disabled")

        self.db.set_system_state("effective_telemetry", effective_telemetry)
        # What this launch runs on beside what the level declares; written on every launch.
        # Logged here, after admission, so the run's own log holds it.
        self.db.set_system_state(LAUNCH_OVERRIDES_KEY, launch_overrides)
        logger.info("Launch overrides: %s", launch_overrides)
        # Compared here, after admission and before the first new batch, so the run's own log holds the lines.
        changes = profile_changes(self._execution_profiles[-1]["profile"], profile)
        for change in changes:
            logger.warning("%s since the save. Exact continuation is not promised from episode %d.", change, self.current_episode)
        if changes:
            self._execution_profiles = [*self._execution_profiles, {"from_episode": self.current_episode, "profile": profile}]
        self.db.set_system_state(EXECUTION_PROFILES_KEY, json.dumps(self._execution_profiles, sort_keys=True))
        # What this level's brain cannot bind: recorded on every run, `[]` when nothing.
        degraded = degraded_lines(level.binding_degradations)
        self.db.set_system_state("binding_degradations", json.dumps(list(degraded)))
        startup_pending = True

        # Training loop
        training_error: BaseException | None = None
        # Set when the open episode is discarded: the counters of the boundary that is published instead.
        boundary_counters: tuple[int, int, ClockLedger] | None = None
        prefix: _EpisodePrefix | None = None
        episode_publication_started = False
        reservation = None
        try:
            if self.max_environment_steps is not None:
                self.db.set_system_state("environment_step_budget_requested", str(self.max_environment_steps))
                self.db.set_system_state("environment_step_budget_stop_rule", "stop_before_vector_step")
            if self.should_shutdown:
                logger.info("[Training] Shutdown requested during initialization, exiting before training starts")
                return

            self.db.set_system_state("training_status", "running")
            self.db.set_system_state("start_time", str(time.time()))

            while self.current_episode < self.max_episodes and not self.should_shutdown and not self.environment_step_budget_reached:
                prefix = None
                reservation = None
                episode_publication_started = False
                owned_attempted = False
                display: tuple[tuple[int, ...], float] | None = None
                if self.max_environment_steps is not None:
                    may_step, shortfall = decide_live_agent_budget(
                        completed=self.completed_live_agent_steps,
                        live_agents=self.population.num_agents,
                        budget=self.max_environment_steps,
                    )
                    if not may_step:
                        self.environment_step_budget_shortfall = shortfall
                        self.environment_step_budget_reached = True
                        break
                episode_start = time.time()
                # Nothing of an open episode reaches a sink: its events wait in memory for the commit.
                self.tb_logger.begin_episode()
                entry_counters = (self.completed_live_agent_steps, self.population.total_steps, self.population.clock_ledger)

                # ENV allocates identity; POP seals genuine initial participation
                # before either consumer becomes active.
                if self._pending_completion is not None:
                    raise RuntimeError("Cannot reset while episode completion is pending")
                if self.boundary_release is None or self.boundary_release.next_batch_episode != self.current_episode:
                    raise RuntimeError("Episode entry requires its installed controller boundary release")
                step = 0
                reservation = self.env.prepare_episode(
                    batch_episode=self.current_episode, release=self.boundary_release, practice_stage=self.population.practice_stage
                )
                self._open_attempt = _OpenAttempt(new_attempt_id(), self.current_episode, self.population.clock_ledger.vector_ticks)
                self.db.open_attempt(
                    attempt_id=self._open_attempt.attempt_id,
                    batch_episode=self.current_episode,
                    world_episodes=reservation.world_episode_seqs,
                )
                self.population.bind_episode_worlds(world_ids=reservation.world_ids, world_episode_seqs=reservation.world_episode_seqs)
                self.population.begin_batch_episode(self.current_episode, planned_horizon=episode_time_limit)
                # This runner starts every declared lane; POP still publishes
                # the authenticated all-participating decision for that roster.
                reset_record, population_activation = self.population.reset(reservation=reservation, retired_world_ids=())
                curiosity_activation = self.exploration.begin_episode(accepted=reset_record.accepted)
                self.env.activate_episode(
                    accepted=reset_record.accepted,
                    population_receipt=population_activation,
                    curiosity_receipt=curiosity_activation,
                )
                self.accepted_episode = reset_record.accepted
                before = self.population.clock_ledger

                # Run episode
                num_agents = self.population.num_agents
                max_steps = episode_time_limit
                # Every sink records the stage and epsilon this episode was played at, not what its commit leaves behind.
                initial_stages = (reservation.practice_stage,) * num_agents
                entry_epsilon = self.population._get_current_epsilon_value()
                if self._feed is not None:
                    self._feed.begin_batch(
                        self.env,
                        attempt_id=self._open_attempt.attempt_id,
                        batch_episode=self.current_episode,
                        stages=initial_stages,
                    )
                affordance_layout = {}
                # The run's declared recording lane (run.envelope.recording.lane), or None when not recording.
                recorded_lane: int | None = None
                if self.recorder is not None:
                    recorded_lane = self.recorder.lane
                    affordance_layout = {
                        name: tuple(position) for name, position in self.env.affordance_map_for_world(lane=recorded_lane).items()
                    }
                    # Where the actor stands before its first decision. The world moves it from here on.
                    recorded_start = self.env.positions[recorded_lane].clone()
                episode_intrinsic_scales = torch.zeros(num_agents, device=self.env.device)
                batch_episode_steps = 0
                episode_live_agent_transitions = 0
                # Successful interaction ticks per lane and affordance: effort, not visits or completions.
                affordance_visits = [defaultdict(int) for _ in range(num_agents)]
                custom_action_uses = [defaultdict(int) for _ in range(num_agents)]  # Track REST, MEDITATE, etc.
                # Pairs of consecutive successful ticks, a repeat included. Lane 0's go to the database.
                affordance_transitions = [defaultdict(lambda: defaultdict(int)) for _ in range(num_agents)]
                last_affordance = [None for _ in range(num_agents)]
                confirmed_completions: list[EpisodeCompletion | None] = [None] * num_agents
                native_outcomes: dict[int, LaneOutcome] = {}
                alive_agents = torch.ones(num_agents, dtype=torch.bool, device=self.env.device)
                reward_program = level.reward_program
                drive = DriveTelemetry.empty(
                    term_ids=tuple(term.id for term in reward_program.terms),
                    term_ledgers=tuple(term.ledger for term in reward_program.terms),
                    term_kinds=tuple(term.kind for term in reward_program.terms),
                    potential_ids=tuple(term.id for term in reward_program.potentials),
                    curiosity=reward_program.intrinsic != "none",
                    num_agents=num_agents,
                    device=self.env.device,
                )
                interactions = InteractionTelemetry.empty(
                    affordance_slots=self.env.affordance_slots, num_agents=num_agents, device=self.env.device
                )

                shutdown_cut = False
                for step in range(max_steps):
                    # Check for shutdown request every step for immediate response
                    if self.should_shutdown:
                        logger.info(f"[Training] Shutdown requested during episode {self.current_episode + 1}, step {step}/{max_steps}")
                        shutdown_cut = True
                        break

                    live_agent_count = int(alive_agents.sum().item())
                    if self.max_environment_steps is not None:
                        may_step, shortfall = decide_live_agent_budget(
                            completed=self.completed_live_agent_steps,
                            live_agents=live_agent_count,
                            budget=self.max_environment_steps,
                        )
                        if not may_step:
                            self.environment_step_budget_shortfall = shortfall
                            self.environment_step_budget_reached = True
                            logger.info(
                                "[Training] Environment-step budget reached at %s/%s live-agent transitions " "(conservative shortfall %s)",
                                self.completed_live_agent_steps,
                                self.max_environment_steps,
                                shortfall,
                            )
                            break

                    if self._feed is not None:
                        self._feed.enter(self.population)
                    agent_state = self.population.step_population(self.env)
                    if self._feed is not None:
                        self._feed.leave(agent_state)
                    self.completed_live_agent_steps += live_agent_count
                    if self.max_environment_steps is not None and self.completed_live_agent_steps == self.max_environment_steps:
                        self.environment_step_budget_shortfall = 0
                        self.environment_step_budget_reached = True

                    # The same entry-eligible canonical row feeds summaries and recordings.
                    active_on_entry = agent_state.info["active_on_entry"]
                    components = agent_state.info["reward_components"]
                    episode_intrinsic_scales = torch.where(active_on_entry, components["runtime_intrinsic_scale"], episode_intrinsic_scales)
                    reward_terms = agent_state.info["reward_terms"]
                    drive = drive.record(
                        eligible=active_on_entry,
                        contributions=reward_terms["terms"],
                        fired=reward_terms["fired"],
                        potentials=reward_terms["potentials"],
                        intrinsic_weight=agent_state.info["intrinsic_weight"],
                        novelty=components["provider_intrinsic_raw"],
                    )
                    interactions = interactions.record(agent_state.info["interaction"])
                    batch_episode_steps += 1
                    episode_live_agent_transitions += int(active_on_entry.sum().item())

                    if "successful_interactions" in agent_state.info:
                        for agent_idx, affordance_name in agent_state.info["successful_interactions"].items():
                            if 0 <= agent_idx < num_agents and bool(active_on_entry[agent_idx].item()):
                                affordance_visits[agent_idx][affordance_name] += 1

                                prev = last_affordance[agent_idx]
                                if prev is not None:
                                    # Record transition: prev → current
                                    affordance_transitions[agent_idx][prev][affordance_name] += 1

                                # Update last affordance for next transition
                                last_affordance[agent_idx] = affordance_name

                    # Track custom action uses (REST, MEDITATE, etc.)
                    for idx in range(num_agents):
                        if not bool(active_on_entry[idx].item()):
                            continue
                        action_id = int(agent_state.actions[idx].item())
                        # Custom actions start after substrate actions
                        if action_id >= self.env.action_space.substrate_action_count:
                            action = self.env.action_space.get_action_by_id(action_id)
                            custom_action_uses[idx][action.name] += 1

                    # A later failed tick can mutate POP and ENV even though it returns no observations.
                    if returned_completions := agent_state.info["episode_completions"]:
                        returned_outcomes = {event.outcome.agent_idx: event for event in self.population.completed_outcomes}
                        for completion in returned_completions:
                            lane = completion.agent_idx
                            native_outcomes[lane] = returned_outcomes[lane]
                            confirmed_completions[lane] = copy.deepcopy(completion)
                    clocks = self.population.clock_ledger
                    if prefix is None:
                        previous_clocks = before
                        td_observation = None
                    else:
                        previous_clocks = prefix.clocks
                        td_observation = prefix.td_observation
                    prefix = _EpisodePrefix(
                        observations=agent_state.observations.detach().clone(),
                        state=self.env.vfs_registry.agent_state().detach().clone(),
                        step_counts=agent_state.survival_times.detach().clone(),
                        completions=tuple(confirmed_completions),
                        native_outcomes=tuple(native_outcomes.values()),
                        intrinsic_scales=episode_intrinsic_scales,
                        epsilon=agent_state.epsilons[0].detach().clone(),
                        # Recording metadata only: the recorded lane's counts.
                        affordance_visits=dict(affordance_visits[recorded_lane]) if recorded_lane is not None else {},
                        custom_action_uses=dict(custom_action_uses[recorded_lane]) if recorded_lane is not None else {},
                        vector_steps=batch_episode_steps,
                        live_transitions=episode_live_agent_transitions,
                        clocks=clocks,
                        survival_by_agent=MappingProxyType({}),
                        td_observation=td_observation,
                        telemetry=self.population.episode_telemetry,
                        drive=drive,
                        interactions=interactions,
                    )
                    registry = self.population.runtime_registry
                    # The registry publishes survival on native ending. During a live lane
                    # the population's independent eligible count is the current witness.
                    survival_by_agent = {}
                    for lane, steps in enumerate(self.population.episode_step_counts.tolist()):
                        if steps > 0:
                            snapshot = registry.get_snapshot_for_agent(lane)
                            if prefix.completions[lane] is None:
                                survival_by_agent[snapshot.agent_id] = steps
                            else:
                                survival_by_agent[snapshot.agent_id] = snapshot.survival_time
                    prefix = replace(prefix, survival_by_agent=MappingProxyType(survival_by_agent))
                    if clocks.optimizer_updates > previous_clocks.optimizer_updates:
                        training = self.population.get_training_metrics()
                        if training["training_step"] == clocks.vector_ticks and training["td_error"] is not None:
                            prefix = replace(prefix, td_observation=(clocks.optimizer_updates, float(training["td_error"])))

                    # Record the run's declared recording lane (run.envelope.recording.lane).
                    if recorded_lane is not None and bool(active_on_entry[recorded_lane].item()):
                        assert self.recorder is not None
                        k = recorded_lane
                        # Get action masks for debugging (which actions were valid)
                        action_masks = agent_state.info["entry_action_masks"][k]

                        if step == 0:
                            self.recorder.begin_episode(
                                self.current_episode, start=recorded_start, position_dtype=self.env.substrate.position_dtype
                            )
                        # Derive the frame residual from its stored terms, not the device telemetry.
                        delivered = float(agent_state.rewards[k].item())
                        extrinsic, intrinsic, shaping, adjustment = (
                            float(components[name][k].item()) for name in ("extrinsic", "intrinsic", "shaping", "adjustment")
                        )

                        self.recorder.record_bound_step(
                            step=step,
                            positions=self.env.positions[k],
                            position_dtype=self.env.substrate.position_dtype,
                            state=self.env.vfs_registry.agent_state()[k],
                            action=(
                                agent_state.actions[k].item() if hasattr(agent_state.actions[k], "item") else int(agent_state.actions[k])
                            ),
                            reward=delivered,
                            extrinsic_reward=extrinsic,
                            intrinsic_reward=intrinsic,
                            shaping_reward=shaping,
                            adjustment_reward=adjustment,
                            composition_reward=derive_composition(delivered, extrinsic, intrinsic, shaping, adjustment),
                            events=event_record(agent_state.info["events"], k),
                            reward_inputs=reward_inputs_for_lane(agent_state.info, reward_program, k),
                            successor_action_masks=agent_state.info["successor_action_masks"][k],
                            interaction=interaction_record(agent_state.info["interaction"], k),
                            active_effects=self.env.effect_records_for_lane(k),
                            done=bool(agent_state.dones[k].item()),
                            q_values=agent_state.info.get("q_values", [None] * num_agents)[k],
                            epsilon=float(agent_state.epsilons[k].item()),
                            action_masks=action_masks,
                            time_of_day=step % self.env.day_length if self.env.enable_temporal_mechanics else None,
                            interaction_progress=(
                                self.env.interaction_progress_fraction(lane=k)
                                if self.env.vtc_interaction_progress_program.has_multi_tick_affordances()
                                else None
                            ),
                        )

                    alive_agents &= ~agent_state.dones
                    if torch.all(agent_state.dones).item() or self.environment_step_budget_reached:
                        break

                if prefix is None or shutdown_cut:
                    # The run stops before this episode is committed: nothing of it reaches a
                    # learner, curriculum, schedule or sink, the final checkpoint is the previous
                    # boundary, and a resume replays the episode in place as an uninterrupted run would.
                    if prefix is None:
                        # Quarantine, not a completed/native boundary.
                        self.env.abandon_episode(accepted=self.accepted_episode, reason="empty_participation")
                    elif self.recorder is not None:
                        self.recorder.discard_episode()
                    self.tb_logger.discard_episode()
                    self._withdraw_open_attempt(reason="shutdown", ticks=batch_episode_steps)
                    boundary_counters = entry_counters
                    break

                # Close surviving lanes before publishing. A lane that ran its whole planned
                # horizon ended at the cap, even when the step budget ran out on that same last step.
                completion_reason: RunnerCompletionReason = "cap"
                if batch_episode_steps < max_steps and self.environment_step_budget_reached:
                    completion_reason = "budget"
                self._pending_completion = self.current_episode
                for agent_idx in range(self.population.num_agents):
                    if self.population.episode_step_counts[agent_idx] > 0 and not self.population.episode_completed[agent_idx]:
                        self.population.flush_episode(agent_idx=agent_idx, reason=completion_reason)
                        # A returned healthy flush confirms this lane before any later
                        # flush, batch commit, or observer operation can fail.
                        completion = self.population.episode_completions[agent_idx]
                        if completion is None:
                            raise RuntimeError("Healthy flush did not publish its lane completion")
                        native_outcomes[agent_idx] = next(
                            event for event in self.population.completed_outcomes if event.outcome.agent_idx == agent_idx
                        )
                        confirmed_completions[agent_idx] = copy.deepcopy(completion)
                        prefix = replace(
                            prefix,
                            completions=tuple(confirmed_completions),
                            native_outcomes=tuple(native_outcomes.values()),
                            clocks=self.population.clock_ledger,
                        )
                        snapshot = self.population.runtime_registry.get_snapshot_for_agent(agent_idx)
                        survival_by_agent = dict(prefix.survival_by_agent)
                        survival_by_agent[snapshot.agent_id] = snapshot.survival_time
                        prefix = replace(prefix, survival_by_agent=MappingProxyType(survival_by_agent))

                completions = prefix.completions
                if any(outcome is None for outcome in completions):
                    raise RuntimeError("Cannot publish a participated lane without its completion")
                completed_outcomes = [outcome for outcome in completions if outcome is not None]
                step_counts = torch.tensor(
                    [outcome.survival_time for outcome in completed_outcomes], dtype=torch.long, device=self.env.device
                )
                final_state = [outcome.final_state.detach().cpu().clone() for outcome in completed_outcomes]
                try:
                    self._complete_training_episode()
                except BaseException:
                    # The POP commitment can succeed before its caller returns. All other
                    # units stay at the last independently acknowledged operation.
                    prefix = replace(
                        prefix,
                        clocks=replace(
                            prefix.clocks,
                            completed_batch_episodes=self.population.clock_ledger.completed_batch_episodes,
                        ),
                    )
                    raise
                # Keep the acknowledged commit even if the final telemetry observer fails.
                prefix = replace(prefix, clocks=self.population.clock_ledger)
                self.population.finish_episode_telemetry()
                prefix = replace(prefix, telemetry=self.population.episode_telemetry)
                stages, epsilon_value = initial_stages, entry_epsilon
                display = stages, epsilon_value
                owned_attempted = True
                self._publish_owned_episode(
                    prefix,
                    endings=tuple(completed_outcomes),
                    outcomes=self.boundary_work["events"],
                    before=before,
                    world_ids=reservation.world_ids,
                    world_episode_seqs=reservation.world_episode_seqs,
                    curriculum_stages=stages,
                    epsilon=epsilon_value,
                )
                if self.env.item_manager is not None:
                    for (world, group), count in sorted(self.env.item_manager.capacity_refusals().items()):
                        logger.info(
                            "Episode %d world %s refused %d spawns at item group %s capacity",
                            self.current_episode,
                            reservation.world_ids[world],
                            count,
                            group,
                        )
                if "practice" in self.boundary_work and self.boundary_work["practice"][1].changed:
                    change = self._practice_record(self.boundary_work["practice"][1])
                    logger.info(
                        "Practice moves from %s to %s after episode %d: %s (window %d samples, sum %.6g)",
                        change["stage"],
                        change["next_stage"],
                        self.current_episode,
                        change["rule"]["when"],
                        change["window_count"],
                        change["window_sum"],
                    )

                intrinsic_scales = episode_intrinsic_scales.detach().cpu()
                intrinsic_weight_value = float(intrinsic_scales[0].item())

                completion = completions[0]
                if completion is None:
                    raise RuntimeError("Cannot publish an episode without a slot-zero completion")
                step_counts_cpu = step_counts.detach().cpu().long()
                stages_cpu = torch.tensor(stages)

                episode_publication_started = True
                self._publish_observed_episode(
                    completion,
                    prefix,
                    recorded=completions[self.recorder.lane] if self.recorder is not None else None,
                    curriculum_stages=tuple(int(stage) for stage in stages_cpu.tolist()),
                    epsilon=epsilon_value,
                    affordance_layout=affordance_layout,
                    affordance_transitions={from_aff: dict(to_affs) for from_aff, to_affs in affordance_transitions[0].items()},
                    observation_schema_hash=level.observation_schema_hash,
                )

                # Phase 3 - Meter dynamics and affordance usage
                # Columns of the registry's agent state roster (stored agent scalars, declaration order)
                state_names = self.env.vfs_registry.agent_state_names
                for idx, agent_id in enumerate(self.population.agent_ids):
                    state_tensor = final_state[idx]
                    if state_tensor is not None:
                        state_dict = {name: state_tensor[i].item() for i, name in enumerate(state_names)}
                        self.tb_logger.log_state(
                            episode=self.current_episode,
                            step=int(step_counts_cpu[idx].item()),
                            state=state_dict,
                            agent_id=agent_id,
                        )

                for idx, visits in enumerate(affordance_visits):
                    if visits:
                        self.tb_logger.log_affordance_usage(
                            episode=self.current_episode,
                            affordance_counts=dict(visits),
                            agent_id=self.population.agent_ids[idx],
                        )

                for idx, uses in enumerate(custom_action_uses):
                    if uses:
                        self.tb_logger.log_custom_action_usage(
                            episode=self.current_episode,
                            action_counts=dict(uses),
                            agent_id=self.population.agent_ids[idx],
                        )

                # Heartbeat log every HEARTBEAT_INTERVAL episodes
                if self.current_episode % self.HEARTBEAT_INTERVAL == 0:
                    elapsed = time.time() - episode_start
                    stage_overview = "/".join(str(int(s.item())) for s in stages_cpu)

                    # Calculate reward breakdown
                    total_reward, extrinsic_reward, intrinsic_reward, shaping_reward, adjustment_reward, composition_reward = (
                        self._episode_rewards(prefix, lane=0, event=native_outcomes.get(0))
                    )

                    logger.info(
                        f"Episode {self.current_episode}/{self.max_episodes} | "
                        f"Live transitions: {int(step_counts_cpu[0].item())} | "
                        f"Reward: {total_reward:.2f} (Extrinsic: {extrinsic_reward:.2f}, "
                        f"Intrinsic: {intrinsic_reward:.2f}, Shaping: {shaping_reward:.2f}, "
                        f"Adjustment: {adjustment_reward:.2f} | Rounding: {composition_reward:.2f}) | "
                        f"ε: {epsilon_value:.3f} | "
                        f"Stage: {stage_overview} | "
                        f"Time: {elapsed:.2f}s"
                    )

                # Detailed summary every SUMMARY_INTERVAL episodes
                if self.current_episode % self.SUMMARY_INTERVAL == 0:
                    # Get training metrics
                    training_metrics = self.population.get_training_metrics()

                    # Get final meters for agent 0
                    final_meter_values = {}
                    if final_state[0] is not None:
                        # Columns of the registry's agent state roster (stored agent scalars, declaration order)
                        state_names = self.env.vfs_registry.agent_state_names
                        final_meter_values = {name: final_state[0][i].item() for i, name in enumerate(state_names)}

                    # Lane 0's offers. Each count is a fact of the resolved decisions, never derived from another.
                    affordance_summary = " | ".join(
                        f"{name}: {counts.effort_ticks} ticks, {counts.interruptions} interrupted, {counts.completions} completed"
                        for name, counts in self._last_offer_counts[0].items()
                    )

                    logger.info("=" * 80)
                    logger.info(f"📊 SUMMARY - Episode {self.current_episode}/{self.max_episodes}")
                    logger.info("-" * 80)
                    logger.info(f"Performance:    Live transitions: {int(step_counts_cpu[0].item())} | Stage: {stage_overview}")
                    logger.info(
                        f"Rewards:        Total: {total_reward:.2f} | "
                        f"Extrinsic: {extrinsic_reward:.2f} | Intrinsic: {intrinsic_reward:.2f} | Shaping: {shaping_reward:.2f} | "
                        f"Adjustment: {adjustment_reward:.2f} | Rounding: {composition_reward:.2f}"
                    )
                    logger.info(f"Exploration:    ε: {epsilon_value:.3f} | Intrinsic Weight: {intrinsic_weight_value:.3f}")
                    learner = self._last_episode_scalars.by_update_clock if self._last_episode_scalars is not None else {}
                    if training_metrics["training_step"] > 0 and "Learner/Loss_Mean" in learner:
                        logger.info(
                            f"Training:       Steps: {training_metrics['training_step']} | "
                            f"Loss: {learner['Learner/Loss_Mean']:.4f} | TD Error: {learner['Learner/TD_Abs_Mean']:.4f}"
                        )
                    if final_meter_values:
                        # Build dynamic meter summary (supports variable meter counts)
                        meter_parts = [f"{name.capitalize()}: {value:.2f}" for name, value in final_meter_values.items()]
                        meter_summary = " | ".join(meter_parts)
                        logger.info(f"Final Meters:   {meter_summary}")
                    logger.info(f"Affordances:    world {reservation.world_ids[0]} | {affordance_summary or 'None'}")

                    # Log custom action usage (REST, MEDITATE, etc.)
                    if custom_action_uses[0]:
                        custom_summary_parts = [f"{name}: {count}" for name, count in custom_action_uses[0].items()]
                        custom_summary = ", ".join(custom_summary_parts)
                        logger.info(f"Custom Actions: {custom_summary}")

                    # Log total interaction ticks for debugging
                    total_interaction_ticks = sum(affordance_visits[0].values()) if affordance_visits[0] else 0
                    total_custom_actions = sum(custom_action_uses[0].values()) if custom_action_uses[0] else 0
                    total_interactions = total_interaction_ticks + total_custom_actions
                    logger.info(
                        f"Interactions:   {total_interaction_ticks} affordance ticks + {total_custom_actions} custom actions = "
                        f"{total_interactions}/{int(step_counts_cpu[0].item())} steps "
                        f"({100 * total_interactions / max(1, int(step_counts_cpu[0].item())):.1f}%)"
                    )
                    logger.info("=" * 80)

                prefix = None  # A checkpoint failure must not republish the completed episode.
                if startup_pending:
                    # A stop can advance the checkpoint sequence without advancing
                    # the episode. Only an actual completion owns these events.
                    self.tb_logger.writer.add_text("Training/Effective_Settings", effective_telemetry, self.current_episode)
                    self.tb_logger.writer.add_text("Training/Launch_Overrides", launch_overrides, self.current_episode)
                    if degraded:
                        self.tb_logger.writer.add_text("Training/Degraded", "\n".join(degraded), self.current_episode)
                    self.tb_logger.log_in_stream_hparams(hparams=self.hparams, metrics={}, step=2 * self.current_episode)
                    startup_pending = False
                self.current_episode += 1
                if periodic_checkpoint_due(completed=self.current_episode, interval=run.envelope.checkpoint_interval):
                    self._publish_checkpoint(save_reason="periodic")
                elif self.current_episode == run.identity.episodes and self._declared_horizon_verdict["status"] in ("passed", "failed"):
                    # The horizon verdict is itself durable.
                    self._publish_checkpoint(save_reason="final")

                if self._declared_horizon_verdict["status"] == "failed":
                    # Finish publication of the healthy boundary before reporting the failed run.
                    break

        except BaseException as error:
            training_error = error
            # Reset, step and cap measurements all read the active world's state.
            # Include its identity even if the error is raised after the last step.
            if reservation is not None and isinstance(error, (ExpressionDomainError, MoveRequestError, NonFiniteRewardError)):
                if isinstance(error, NonFiniteRewardError):
                    error.add_note(f"phase=reward site={error.site} inputs={error.operands}")
                    for source_field in error.source_fields:
                        key = f"levels/{self.level_name}/{source_field}"
                        location = self.compiled.source_map.lookup(key)
                        if location is not None:
                            error.add_note(f"{key} at {location}")
                    lanes: tuple[int, ...] = ()
                    if error.lane is not None:
                        lanes = (error.lane,)
                elif isinstance(error, MoveRequestError):
                    lanes = error.rows
                else:
                    lanes = error.worlds
                error.add_note(f"tick={step}")
                for lane in lanes:
                    error.add_note(
                        f"world={reservation.world_ids[lane]} actor={self.population.agent_ids[lane]} "
                        f"episode={reservation.world_episode_seqs[lane]}"
                    )
            try:
                self._withdraw_open_attempt(
                    reason="shutdown" if isinstance(error, KeyboardInterrupt) else "failure",
                    ticks=0 if prefix is None else prefix.vector_steps,
                )
            except Exception as history_error:
                # The next launch settles the attempt. Keep the error that stopped training.
                error.add_note(f"The attempt history was not updated: {history_error}")
            if prefix is None or self._captured.clocks.completed_batch_episodes == before.completed_batch_episodes:
                # A valid first tick or a terminal peer does not commit a vector batch.
                # The open population is quarantined with this runner. Only its immutable
                # earlier snapshot is eligible for replay or continuation.
                if self.recorder is not None:
                    self.recorder.discard_episode()
                if self.tb_logger.episode_open:
                    self.tb_logger.discard_episode()
                boundary_counters = (
                    self._published.clocks.eligible_transitions,
                    self._published.clocks.vector_ticks,
                    self._published.clocks,
                )
            if prefix is not None:
                assert reservation is not None
                try:
                    if display is None:
                        stages = initial_stages
                        epsilon_value = float(prefix.epsilon.item())
                    else:
                        stages, epsilon_value = display
                    self._report_failed_episode(
                        prefix,
                        open_lane_reason="shutdown" if isinstance(error, KeyboardInterrupt) else "failure",
                        publication_started=episode_publication_started,
                        owned_attempted=owned_attempted,
                        before=before,
                        world_ids=reservation.world_ids,
                        world_episode_seqs=reservation.world_episode_seqs,
                        curriculum_stages=stages,
                        epsilon=epsilon_value,
                        affordance_layout=affordance_layout,
                        observation_schema_hash=level.observation_schema_hash,
                    )
                except BaseException as report_error:
                    _raise_with_secondary_failure(error, report_error)
            raise
        finally:
            try:
                self._drain_recording()
                self._finalize_training(failed=training_error is not None, boundary_counters=boundary_counters)
            except BaseException as final_error:
                if training_error is not None:
                    _raise_with_secondary_failure(training_error, final_error)
                raise

    def _finalize_training(self, *, failed: bool, boundary_counters: tuple[int, int, ClockLedger] | None) -> None:
        assert self.population is not None
        total_steps, clock_ledger = self.population.total_steps, self.population.clock_ledger
        if boundary_counters is not None:
            # A discarded episode's steps are in no published state: report the boundary's counters.
            self.completed_live_agent_steps, total_steps, clock_ledger = boundary_counters
        if self.max_environment_steps is not None:
            shortfall = self.max_environment_steps - self.completed_live_agent_steps
            if shortfall < 0:
                raise RuntimeError(f"environment-step budget overshot: {self.completed_live_agent_steps} > {self.max_environment_steps}")
            self.environment_step_budget_shortfall = shortfall
            self.db.set_system_state("environment_step_budget_realized", str(self.completed_live_agent_steps))
            self.db.set_system_state("environment_step_budget_shortfall", str(shortfall))

        # Finalization begins only after both environment and population initialization.
        assert self.env is not None
        # A clean stop before the first indivisible step retains the bootstrap donor.
        stopped_at_initial = self.env.world_phase == "bootstrap-ready" and (
            self.should_shutdown or self.environment_step_budget_reached or self.max_episodes == 0
        )
        retained_initial_is_published = self.current_episode == 0 and self._committed_checkpoint_sequence is not None
        if (
            self._final_checkpoint_episode != self.current_episode
            and not retained_initial_is_published
            and not failed
            and self._drain_error is None
            and self._pending_completion is None
            # A discarded episode leaves the retained boundary snapshot current.
            and (self.env.world_phase == "released-completed" or stopped_at_initial or boundary_counters is not None)
        ):
            self._publish_checkpoint(save_reason="final")

        # A failed observer can leave a released boundary. Do not summarize an invalid open episode.
        if (not failed or self.env.world_phase == "released-completed") and self.tb_logger.segment_open and hasattr(self, "hparams"):
            final_metrics: dict[str, float] = {
                "final_episode": self.current_episode,
                "total_training_steps": total_steps,
                **asdict(clock_ledger),
            }
            self.tb_logger.log_in_stream_hparams(hparams=self.hparams, metrics=final_metrics, step=2 * self.current_episode + 1)
