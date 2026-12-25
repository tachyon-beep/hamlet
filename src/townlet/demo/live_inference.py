"""The viewer's server: it shows training, plays checkpoints or a fresh policy, and replays recordings.

Every connection follows its own source at its own pace (``townlet.demo.viewer_sessions``). Policy play is
shared: a decision is played when a connection asks for one that nobody has seen yet. The view, chosen at
launch, limits what any connection receives (``townlet.demo.viewer_frames``).
"""

from townlet.supported_system import SUPPORTED, UNSUPPORTED_SYSTEM

if __name__ == "__main__" and not SUPPORTED:
    raise SystemExit(UNSUPPORTED_SYSTEM)

import argparse
import asyncio
import json
import logging
import math
import os
from collections.abc import AsyncIterator, Collection, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, get_args

import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from townlet.config.evaluation_config import RewardMetric
from townlet.config.exploration_policy import ExplorationRuntime, build_exploration
from townlet.config.run_config import MAX_RUN_COUNT, MAX_RUN_SEED
from townlet.config.world_roster import WorldRosterDeclaration, validate_world_snapshot
from townlet.curriculum.base import CurriculumManager
from townlet.curriculum.factory import build_curriculum
from townlet.curriculum.practice_state import PracticeState
from townlet.demo.attempts import AttemptRecord
from townlet.demo.database import (
    read_attempt_history,
    read_named_attempts,
    read_recording_roots,
    read_scoped_recordings,
    read_system_state,
    read_withdrawn_attempts,
)
from townlet.demo.decision_record import REWARD_COMPONENTS, DecisionCapture
from townlet.demo.effective_telemetry import LAUNCH_OVERRIDES_KEY, recorded_episode_limit
from townlet.demo.evaluation_view import (
    DecisionStream,
    EvaluationRunView,
    ServingCuriosity,
    configure_policy,
    held_out_world_identity,
    policy_randomness,
    resolve_evaluation_view,
)
from townlet.demo.presentation import build_bar_roster, presentation_payload
from townlet.demo.run_identity import read_training_run
from townlet.demo.training_feed import FeedReader, FeedWatch, cancel_request, feed_path, request_world
from townlet.demo.viewer_access import FRONTEND_DEV_ORIGINS, LOOPBACK_HOST, viewer_origins
from townlet.demo.viewer_frames import VIEWS, Message, ParticipantView, View, ViewedLevel, decision_status
from townlet.demo.viewer_sessions import (
    PLAY_LOG_BYTES,
    CommandRefusedError,
    Layout,
    PlayLog,
    RecordingSource,
    Source,
    TrainingSource,
    ViewerSession,
    attempt_status,
    gap,
)
from townlet.device import process_device
from townlet.environment.reward_ledger import RunningLedger, derive_composition
from townlet.environment.vectorized_env import WorldReceiptIssuer
from townlet.environment.viewer_world import ViewerWorld
from townlet.exploration.scoped_curiosity import CuriosityBank
from townlet.exploration.world_curiosity_state import WorldCuriosityDescriptor
from townlet.measures import WorldEnding, measure_episode
from townlet.population.vectorized import TELEMETRY_SCHEMA_VERSION, VectorizedPopulation
from townlet.recording.data_structures import UnsupportedRecordingFormatError
from townlet.recording.replay import ReplayManager
from townlet.substrate.description import SubstrateDescription
from townlet.training.checkpoint_utils import (
    assert_checkpoint_identity,
    recorded_seed_refusal,
    validate_demo_checkpoint_payload,
    validate_demo_checkpoint_runtime_fields,
    validate_demo_continuation_fields,
    validate_demo_world_boundary,
)
from townlet.training.episode import CompletionReason
from townlet.training.load_modes import (
    CheckpointRef,
    CheckpointRefusedError,
    RefusedSave,
    check_run_id,
    filename_boundary,
    load_changed_checkpoint,
    run_directory,
)
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

logger = logging.getLogger(__name__)


#: The fastest a connection may ask to go, as a multiple of the launch's pace.
MAX_SPEED = 1000.0


def _json_kind(value: object) -> str:
    """Name a decoded JSON value by its JSON kind, as a client would write it."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "a boolean"
    if isinstance(value, (int, float)):
        return "a number"
    if isinstance(value, str):
        return "a string"
    if isinstance(value, dict):
        return "an object"
    return "an array"


def frame_text(message: Mapping[str, Any]) -> str:
    """The text of one received WebSocket frame, refusing a binary frame."""
    text = message.get("text")
    if not isinstance(text, str):
        raise CommandRefusedError(None, "WebSocket frames must be text carrying a JSON object, not binary data.", private=False)
    return text


def parse_command(text: str) -> dict[str, Any]:
    """Decode one client frame into a command object, refusing anything that is not a JSON object."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise CommandRefusedError(None, f"WebSocket payload is not JSON: {error}", private=False) from None
    if not isinstance(data, dict):
        raise CommandRefusedError(None, f"WebSocket payload must be a JSON object, got {_json_kind(data)}.", private=False)
    return data


_RECORDING_FILTERS = ("stage", "reason", "min_reward", "max_reward", "limit")
#: The filters on what a participant's rows show. Any other would tell it about a field that they leave out.
_PARTICIPANT_FILTERS = ("min_reward", "max_reward", "limit")
#: How many withdrawn attempts a connection that joins training is told of.
_WITHDRAWN_TOLD = 20


def _recording_filters(data: Mapping[str, Any], view: View) -> dict[str, Any]:
    """Validate ``list_recordings`` filters; every filter is optional, and ``limit`` lists 100 rows unless given."""
    command = "list_recordings"
    filters = data.get("filters", {})
    if not isinstance(filters, dict):
        raise CommandRefusedError(command, f"list_recordings 'filters' must be an object, got {_json_kind(filters)}.", private=False)
    if view != "operator" and not filters.keys() <= set(_PARTICIPANT_FILTERS):
        raise CommandRefusedError(command, "A participant can filter only on what its rows show.", private=True)
    unknown = sorted(set(filters) - set(_RECORDING_FILTERS))
    if unknown:
        raise CommandRefusedError(
            command, f"list_recordings has no filter {unknown[0]!r}. It has {', '.join(_RECORDING_FILTERS)}.", private=False
        )
    stage, reason = filters.get("stage"), filters.get("reason")
    if stage is not None and type(stage) is not int:
        raise CommandRefusedError(command, f"list_recordings filter 'stage' must be an integer, got {_json_kind(stage)}.", private=False)
    if reason is not None and not isinstance(reason, str):
        raise CommandRefusedError(command, f"list_recordings filter 'reason' must be a string, got {_json_kind(reason)}.", private=False)
    for key in ("min_reward", "max_reward"):
        bound = filters.get(key)
        if bound is not None and (isinstance(bound, bool) or not isinstance(bound, int | float)):
            raise CommandRefusedError(command, f"list_recordings filter {key!r} must be a number, got {_json_kind(bound)}.", private=False)
    limit = filters.get("limit", 100)
    if type(limit) is not int or limit <= 0:
        raise CommandRefusedError(command, "list_recordings filter 'limit' must be a positive integer.", private=False)
    selected = {"stage": stage, "reason": reason, "limit": limit}
    return {**selected, "min_reward": filters.get("min_reward"), "max_reward": filters.get("max_reward")}


@dataclass(slots=True)
class _ServedEpisode:
    """One open viewer episode: begun by exactly one population reset, advanced one decision at a time."""

    policy_mode: str
    max_steps: int
    agents: list[dict[str, Any]]
    #: Names this playing of the episode. Policy play never offers its decisions to a learner.
    attempt: str
    #: The worlds that are shown. The others are played with them.
    lanes: tuple[int, ...]
    #: By shown world: what its decisions were paid so far.
    ledgers: dict[int, RunningLedger]
    #: By shown world: its capture from the first decision on, why it ended and its latest offer readings.
    captures: dict[int, DecisionCapture]
    reasons: dict[int, CompletionReason]
    offers: dict[int, list[Any]]
    steps: int


@dataclass(frozen=True, slots=True)
class _CheckedSave:
    """What the checks of a save read or built, before anything of it is served."""

    boundary: Mapping[str, Any]
    world: Mapping[str, Any]
    #: The practice stage it was saved in, on a level that declares practice.
    stage: str | None
    curriculum: CurriculumManager
    #: None for held-out worlds, whose curiosity is built with them.
    curiosity: ServingCuriosity | None


@dataclass(frozen=True, slots=True)
class _RunHistory:
    """What the run database says of attempts whose feed has ended (``viewer_sessions.RunHistory``)."""

    db_path: Path
    feed: FeedWatch

    def mark(self) -> object:
        # A trainer writes the database before its feed, so a new feed or a further save means that there is news.
        try:
            reader = self.feed.reader()
        except OSError, ValueError:
            return None
        return reader.identity.feed_id, reader.refresh().saves

    def attempts(self, attempt_ids: Collection[str]) -> Mapping[str, AttemptRecord] | None:
        try:
            return read_named_attempts(self.db_path, attempt_ids)
        except (OSError, ValueError) as error:
            logger.debug("Could not read what became of %d attempts: %s", len(attempt_ids), error)
            return None


def build_agent_telemetry_payload(
    population: VectorizedPopulation | None,
    episode_index: int | None = None,
) -> dict[str, Any]:
    """Build JSON-safe telemetry snapshot for all agents."""
    if population is None:
        return {
            "schema_version": TELEMETRY_SCHEMA_VERSION,
            "episode_index": episode_index,
            "agents": [],
        }

    return population.build_telemetry_snapshot(episode_index=episode_index)


class LiveInferenceServer:
    """Serves the viewer's WebSocket and owns the worlds and policy that checkpoint play uses.

    Building the policy and resetting viewer worlds draw from the ambient RNG of the process
    that constructs this class, so it is isolated from training only when it owns its process
    (``run_server``, or the child of ``townlet.demo.inference_worker.InferenceSession``).
    """

    def __init__(
        self,
        checkpoint_dir: Path | str,
        level_name: str | None = None,
        port: int = 8766,
        step_delay: float = 0.2,
        total_episodes: int | None = None,
        config_dir: Path | str | None = None,  # Config pack directory
        *,
        world_roster: WorldRosterDeclaration,
        source_run_id: str,
        viewer_overrides: Mapping[str, object] | None = None,
        source_db_path: Path | str | None = None,
        extra_origins: Sequence[str] = (),
        view: View = "operator",
        watch_world: str | None = None,
        play_log_bytes: int = PLAY_LOG_BYTES,
    ):
        """Initialize live inference server.

        Args:
            checkpoint_dir: Directory containing training checkpoints
            level_name: Which level to run. Required.
            world_roster: World identities recorded for the selected run.
            port: WebSocket port
            step_delay: Delay between decisions in seconds at speed 1 (0.2 = 5 decisions/sec)
            total_episodes: Expected total episodes for training run (for progress gauge)
            config_dir: Optional config pack directory
            source_db_path: The run's metrics database. The training feed lies beside it, and replay reads the
                run's recording index and admitted recording roots from it. Both need it.
            extra_origins: Browser origins allowed by CORS besides ``FRONTEND_DEV_ORIGINS``
            view: Who watches. A ``participant`` receives only what the agent itself may know, and no command
                can widen that.
            watch_world: The world shown first, and the only one a participant can follow. By default the
                roster's first.
            play_log_bytes: Decisions of policy play kept for each shown world, in bytes.
        """
        self.allowed_origins = viewer_origins(extra_origins)
        if not isinstance(world_roster, WorldRosterDeclaration):
            raise ValueError("live inference requires an explicit world roster")
        self.world_roster = world_roster
        if view not in VIEWS:
            raise ValueError(f"view must be one of {', '.join(VIEWS)}, got {view!r}")
        self.view: View = view
        if watch_world is None:
            watch_world = world_roster.world_ids[0]
        self.watch_world = watch_world
        if self.watch_world not in world_roster.world_ids:
            raise ValueError(f"This run has no world {watch_world!r} to follow. Its worlds are {', '.join(world_roster.world_ids)}.")
        self.source_run_id = check_run_id(source_run_id)
        self.viewer_overrides: dict[str, object] = {}
        if viewer_overrides is not None:
            self.viewer_overrides.update(viewer_overrides)
        self.evaluation_view: EvaluationRunView
        self.decision_stream: DecisionStream
        self.checkpoint_sequence: int | None = None
        self.current_checkpoint_sha256: str | None = None
        self.source_db_path: Path | None = None
        self._feed: FeedWatch | None = None
        if source_db_path is not None:
            self.source_db_path = Path(source_db_path)
            run = read_training_run(self.source_db_path)
            if run.run_id != self.source_run_id or run.world_roster != self.world_roster:
                raise ValueError("Logical model source disagrees with the requested run or roster")
            self._feed = FeedWatch(self.source_db_path)
        self.checkpoint_dir = Path(checkpoint_dir)
        if level_name is None:
            raise ValueError("level_name is required for live inference; implicit default level selection is not supported.")
        self.level_name = level_name
        self.port = port
        self.step_delay = step_delay
        if total_episodes is not None and (type(total_episodes) is not int or not 0 <= total_episodes <= MAX_RUN_COUNT):
            raise ValueError(f"total_episodes must be a non-negative integer or None (at most {MAX_RUN_COUNT})")
        self.total_episodes = total_episodes
        if config_dir is None:
            raise ValueError("LiveInferenceServer requires config_dir to compile the universe.")
        self.config_dir = Path(config_dir)
        self.compiler = UniverseCompiler()
        self.compiled_universe: CompiledUniverse | None = None
        self.run_seed: int | None = None
        # The pack's declared run seed, once this viewer has compiled the pack itself.
        self.declared_run_seed: int | None = None

        self.device = process_device()
        self.clients: set[ViewerSession] = set()
        self._connections: set[asyncio.Task[Any]] = set()
        #: When connections stop showing decisions because the server is stopping, in loop time.
        self._stopping: float | None = None

        # Current checkpoint tracking
        self.current_checkpoint_path: Path | None = None
        self.current_checkpoint_episode: int = 0
        #: A newer save that could not take the place of the current one. It is not tried again.
        self._refused_save: RefusedSave | None = None
        self.current_epsilon: float = 0.0
        #: Learner updates behind the served policy. A fresh one has none.
        self.current_optimizer_updates = 0

        # Environment and agent
        self.env: ViewerWorld | None = None
        self.viewed: ViewedLevel | None = None
        self.population: VectorizedPopulation | None = None
        self.curriculum: CurriculumManager | None = None
        self.exploration: ExplorationRuntime | None = None
        self.curiosity_bank: CuriosityBank | None = None
        self.serving_curiosity: ServingCuriosity | None = None

        # Policy play. The lock covers every use of the served worlds and policy.
        self._episode_lock = asyncio.Lock()
        self.current_episode = 0
        self._served: _ServedEpisode | None = None
        self._play_log_bytes = play_log_bytes
        #: What the served policy has shown, by world. A new model starts new logs.
        self._logs: dict[str, PlayLog] = {}
        # If true, look for a newer checkpoint before each episode.
        self.auto_checkpoint_mode = False

        @asynccontextmanager
        async def lifespan(_: FastAPI) -> AsyncIterator[None]:
            await self.startup()
            try:
                yield
            finally:
                await self.shutdown()

        # FastAPI app
        self.app = FastAPI(title="Hamlet Live Inference Server", lifespan=lifespan)

        # CORS for the frontend: only listed origins, and no credentials.
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=list(self.allowed_origins),
            allow_methods=["*"],
            allow_headers=["*"],
        )

        # Register routes
        self.app.websocket("/ws")(self.websocket_endpoint)
        self.app.websocket("/ws/training")(self.websocket_endpoint)  # Same endpoint, different name

    def _build_agent_telemetry(self) -> dict[str, Any]:
        """Return telemetry payload for current agent registry."""
        return build_agent_telemetry_payload(self.population, episode_index=None if self.population is None else self.current_episode)

    def _build_observer_metadata(self) -> dict[str, Any]:
        """What a frontend needs to render the universe without knowing what the game is.

        ``meters``: the bar roster, ``{name, index, bounds}`` per drawn variable
        (:func:`~townlet.demo.presentation.build_bar_roster`).
        ``presentation``: the pack's opt-in ``presentation`` declaration as JSON, read from the
        compiled artifact, or ``None`` if the pack omits it. ``day_length`` gives
        the period of the selected level's clock, if active.
        """
        if self.compiled_universe is None:
            return {"meters": [], "presentation": None, "day_length": None}
        settings = self.compiled_universe.get_level(self.level_name).settings
        clock_enabled = self.compiled_universe.stratum.stratum.temporal_support == "enabled" and settings.active_temporal
        return {
            "day_length": settings.day_length if clock_enabled else None,
            "meters": build_bar_roster(self.compiled_universe, self.level_name),
            "presentation": presentation_payload(self.compiled_universe.presentation),
        }

    def _build_substrate_metadata(self) -> SubstrateDescription | None:
        """Publish the served substrate's geometry without inferring it from a class."""
        return self.env.substrate.describe() if self.env is not None else None

    async def startup(self):
        """Initialize environment and start checkpoint monitoring."""
        logger.info("Starting live inference server")

        # Initialize environment and components
        self._initialize_components()

        # Load initial checkpoint
        await self._check_and_load_checkpoint()

        logger.info(f"Loaded checkpoint: {self.current_checkpoint_path.name if self.current_checkpoint_path else 'None'}")

    async def shutdown(self):
        """Cleanup on shutdown."""
        self._abandon_served_episode()
        if self._feed is not None:
            self._feed.close()
        logger.info("Live inference server shut down")

    def select_run_seed(self, seed: int) -> None:
        """Serve a run whose training launch selected an explicit seed in place of the declared one.

        Call once, before startup compiles the pack. The viewer builds its world before any
        checkpoint exists, so it is told the seed (``--run-seed``) and reads the level through the
        same launch view the trainer used. Each checkpoint then verifies the selection.
        """
        if self.run_seed is not None or self.compiled_universe is not None:
            raise RuntimeError("A run seed is selected once, before the viewer starts")
        if type(seed) is not int or not 0 <= seed <= MAX_RUN_SEED:
            raise ValueError(f"A run seed must be a non-negative integer at most {MAX_RUN_SEED}, got {seed!r}")
        self.run_seed = seed

    def _initialize_components(self):
        """Initialize environment and agent components."""
        logger.info("Compiling universe for live inference from %s", self.config_dir)
        compiled = self.compiler.compile(self.config_dir, write_cache=False)
        self.declared_run_seed = compiled.get_level(self.level_name).run.identity.seed
        if self.run_seed is not None:
            compiled = compiled.with_run_seed(self.level_name, self.run_seed)
        self._initialize_source(compiled)

    def _initialize_source(self, compiled: CompiledUniverse) -> None:
        """Use the source run's geometry for observer validation, including offline evaluation."""
        self.compiled_universe = compiled
        level_meta = compiled.get_level(self.level_name)

        run = level_meta.run
        if self.total_episodes is None:
            self.total_episodes = run.identity.episodes
            if self.source_db_path is not None:
                record = read_system_state(self.source_db_path, LAUNCH_OVERRIDES_KEY)
                if record is not None:
                    self.total_episodes = recorded_episode_limit(record, declared=run.identity)
        logger.info("Expected total training episodes: %s", self.total_episodes)
        policy = self.compiled_universe.exploration_policy_for_level(self.level_name)
        num_agents = run.identity.worlds
        world_ids = self.world_roster.world_ids
        self.env = ViewerWorld.from_universe(
            self.compiled_universe,
            level_name=self.level_name,
            num_agents=num_agents,
            device=self.device,
            world_roster=self.world_roster,
            training_seed=run.identity.seed,
            lane_world_ids=world_ids,
        )
        practice = level_meta.practice_program
        if practice is not None:
            # A fresh policy plays where training starts. A checkpoint brings its own stage.
            self.env.select_practice_stage(practice.stage_names[practice.initial_stage])
        self.viewed = ViewedLevel(compiled, self.level_name, self.env.substrate.describe(), action_names=self.env.get_action_names())
        evaluation_hash = level_meta.evaluation_hash
        assert evaluation_hash is not None
        self.evaluation_view = resolve_evaluation_view(
            level_meta.evaluation,
            evaluation_hash=evaluation_hash,
            policy_identity=self.compiled_universe.resume_hash_for_level(self.level_name),
            exploration_policy=policy,
            time_limit=level_meta.settings.episode.time_limit,
            overrides=self.viewer_overrides,
            world_identity=self.env.semantic_execution_identity,
        )

        self._initialize_population()
        if policy.strategy == "none" or self.evaluation_view.curiosity_initialization == "fresh":
            self._bind_serving_curiosity(self._serving_curiosity(source_bank=None))

    def _initialize_population(self) -> None:
        """The viewer and the evaluator each start with their own rollout memory and clocks."""
        assert self.env is not None and self.compiled_universe is not None
        level_meta = self.compiled_universe.get_level(self.level_name)
        run = level_meta.run
        policy = self.compiled_universe.exploration_policy_for_level(self.level_name)
        world_ids = self.env.world_ids
        num_agents = self.env.num_agents
        self.curriculum = build_curriculum()

        def issue_bank_receipts(bank: CuriosityBank) -> WorldReceiptIssuer:
            self.curiosity_bank = bank
            return WorldReceiptIssuer(owner=bank)

        def validate_committed_batch(*, batch_episode: int, outcomes: tuple[Any, ...]) -> None:
            if self.population is None:
                raise RuntimeError("live exploration requires its population owner")
            self.population.validate_committed_batch(batch_episode=batch_episode, outcomes=outcomes)

        def validate_parent_cadence(*, cadence: Any, mode: str, accepted: Any, parent_restore: Any) -> None:
            if self.population is None:
                raise RuntimeError("live exploration requires its population owner")
            self.population.validate_parent_cadence(cadence=cadence, mode=mode, accepted=accepted, parent_restore=parent_restore)

        obs_dim = level_meta.token_spec.total_dims
        self.exploration = build_exploration(
            policy=policy,
            descriptor=WorldCuriosityDescriptor.from_policy(
                policy,
                world_ids=world_ids,
                observation_dim=obs_dim,
                action_dim=self.env.action_dim,
                training_seed=self.env.vfs_randomness.context.training_seed,
            ),
            device=self.device,
            validate_accepted_episode=self.env.validate_accepted_episode,
            issuer_factory=issue_bank_receipts,
            report_allocation=lambda estimate: logger.info("Live curiosity allocation estimate: %r", estimate),
            validate_committed_batch=validate_committed_batch,
            validate_parent_cadence=validate_parent_cadence,
        )
        self.population = VectorizedPopulation(
            env=self.env,
            curriculum=self.curriculum,
            exploration=self.exploration,
            agent_ids=[f"agent_{i}" for i in range(num_agents)],
            device=self.device,
            obs_dim=obs_dim,
            action_dim=self.env.action_dim,
            brain_config=level_meta.brain,
            learner_config=level_meta.learner,
            run_config=run,
        )
        self.decision_stream = DecisionStream(self.population.q_network, self.evaluation_view.seed, tuple(world_ids), self.device)
        configure_policy(self.population.q_network, self.evaluation_view.policy_mode)
        self.curriculum.initialize_population(num_agents)

    def _serving_curiosity(self, *, source_bank: Any) -> ServingCuriosity:
        if self.compiled_universe is None or self.env is None:
            raise RuntimeError("Serving curiosity requires initialized serving components")
        level = self.compiled_universe.get_level(self.level_name)
        return ServingCuriosity(
            policy=self.compiled_universe.exploration_policy_for_level(self.level_name),
            view=self.evaluation_view,
            world_ids=tuple(self.env.world_ids),
            observation_dim=level.token_spec.total_dims,
            action_dim=self.env.action_dim,
            training_seed=level.run.identity.seed,
            device=self.device,
            source_bank=source_bank,
        )

    def _bind_serving_curiosity(self, curiosity: ServingCuriosity) -> None:
        if self.env is None:
            raise RuntimeError("Serving curiosity requires the viewer world")
        self.env.bind_serving_curiosity(curiosity)
        self.serving_curiosity = curiosity

    def _require_serving_curiosity(self) -> ServingCuriosity:
        if self.serving_curiosity is None:
            raise RuntimeError("source_snapshot serving curiosity requires a loaded checkpoint")
        return self.serving_curiosity

    async def _check_and_load_checkpoint(self) -> bool:
        """Check for new checkpoints and load if available. Raise if the latest cannot be served.

        Returns:
            True if a new checkpoint was loaded
        """
        async with self._episode_lock:
            return await self._load_latest_checkpoint()

    async def _load_latest_checkpoint(self) -> bool:
        changed = load_changed_checkpoint(
            self.checkpoint_dir,
            run_id=self.source_run_id,
            current=(self.current_checkpoint_path, self.current_checkpoint_sha256),
            refused=self._refused_save,
        )
        if changed is None:
            return False
        latest, checkpoint = changed
        loaded = self._install_checkpoint(latest, checkpoint=checkpoint, held_out=False)
        self._refused_save = None
        await self._broadcast_to_clients(loaded)
        return True

    async def _load_next_checkpoint(self) -> bool:
        """Load a newer save if there is one. If it cannot be served, say so once and keep the policy in use.

        Only a fault of the save is dealt with here. Any other error is the caller's.
        """
        try:
            return await self._load_latest_checkpoint()
        except CheckpointRefusedError as error:
            told, self._refused_save = self._refused_save, error.save
            if error.save != told:
                logger.warning("The latest save cannot be served, so the earlier policy stays in use: %s", error)
                await self._broadcast_to_clients(self._refused_save_message(error.save))
            return False

    @staticmethod
    def _refused_save_message(save: RefusedSave) -> Message:
        named: Message = {"model": None, "episode": None}
        if save.path is not None:
            named = {"model": save.path.stem, "episode": filename_boundary(save.path)[1]}
        return {"type": "save_refused", **named, "reason": save.reason}

    def _start_held_out_worlds(self) -> None:
        """Start the declared experiment worlds from their own initial values and episode zero."""
        assert self.compiled_universe is not None
        compiled = self.compiled_universe
        self.world_roster = compiled.evaluation_worlds.world_roster
        self.watch_world = self.world_roster.world_ids[0]
        view = self.evaluation_view
        self.env = ViewerWorld.from_universe(
            compiled,
            level_name=self.level_name,
            num_agents=len(self.world_roster.world_ids),
            device=self.device,
            world_roster=self.world_roster,
            training_seed=view.seed,
            lane_world_ids=self.world_roster.world_ids,
        )
        world_identity = held_out_world_identity(compiled, self.level_name, view.seed)
        self.evaluation_view = replace(view, world_identity=world_identity)
        self._initialize_population()

    def _install_checkpoint(self, latest: CheckpointRef, *, checkpoint: dict[str, Any], held_out: bool) -> dict[str, Any]:
        """Replace the served policy with the verified publication, or raise and change nothing if it does not fit."""
        logger.info("Loading checkpoint %s (next episode %d)", latest.path.name, latest.next_episode)
        try:
            checked = self._check_checkpoint(latest, checkpoint=checkpoint, held_out=held_out)
        except ValueError as error:
            raise CheckpointRefusedError(RefusedSave(latest.path, latest.sha256, str(error), None)) from error
        # The new model takes over at once. An episode that the old one was playing ends where it is.
        self._abandon_served_episode()
        return self._serve_checkpoint(latest, checked, checkpoint=checkpoint, held_out=held_out)

    def _check_checkpoint(self, latest: CheckpointRef, *, checkpoint: dict[str, Any], held_out: bool) -> _CheckedSave:
        """Compare the publication with this experiment. This reads the served worlds and policy and changes neither."""
        publication = checkpoint["checkpoint_boundary"]
        if publication["next_episode"] != latest.next_episode or publication["checkpoint_sequence"] != latest.sequence:
            raise ValueError("Checkpoint boundary disagrees with the selected publication")

        # The serving path must run the identity guard: digest verification above is
        # INTEGRITY (file not corrupted), not IDENTITY (checkpoint matches this universe). This is the tech-demo path; without the
        # gate it renders an agent trained against a different universe with no error.
        # Raising HERE means no weights are applied below, so the server keeps serving
        # its previous valid checkpoint. No `if ... is not None:` softening — that is
        # the silent skip that would render a mismatched agent.
        if self.compiled_universe is None:
            raise RuntimeError("compiled_universe is None: _initialize_components() must run before a checkpoint can be validated.")
        if self.population is None:
            raise RuntimeError("population is None: _initialize_components() must run before a checkpoint can be validated.")
        if self.env is None:
            raise RuntimeError("env is None: _initialize_components() must run before a checkpoint can be validated.")
        if self.curriculum is None:
            raise RuntimeError("curriculum is None: _initialize_components() must run before a checkpoint can be validated.")

        validate_demo_checkpoint_payload(checkpoint)
        selected = self.compiled_universe.get_level(self.level_name).run.identity.seed
        refusal = recorded_seed_refusal(
            checkpoint,
            selected=selected,
            declared=selected if self.declared_run_seed is None else self.declared_run_seed,
            overridden=self.run_seed is not None,
        )
        if refusal is not None:
            raise ValueError(f"Cannot serve {latest.path.name}: {refusal} when starting the viewer.")
        assert_checkpoint_identity(checkpoint, self.compiled_universe, self.level_name)

        # Validate every outer and nested runtime-bound value before the serving
        # path mutates anything. Stage the selected viewer curriculum independently.
        validate_demo_checkpoint_runtime_fields(
            checkpoint,
            num_agents=self.population.num_agents,
        )
        validate_demo_world_boundary(checkpoint)
        validate_demo_continuation_fields(checkpoint)
        boundary = checkpoint["native_boundary"]
        world = validate_world_snapshot(
            boundary["world_state"],
            boundary["kind"],
            self.world_roster,
            self.compiled_universe.get_level(self.level_name).run.identity.seed,
            self.env.semantic_execution_identity,
        )
        practice = self.compiled_universe.get_level(self.level_name).practice_program
        stage: str | None = None
        if practice is not None:
            saved = PracticeState.from_state(practice, checkpoint["practice_state"], completed_batches=checkpoint["episode"])
            stage = practice.stage_names[saved.stage]
        population_state = checkpoint["population_state"]
        policy = self.compiled_universe.exploration_policy_for_level(self.level_name)
        curiosity_consumed = policy.strategy != "none" and self.evaluation_view.curiosity_initialization == "source_snapshot"
        self.population.validate_observer_checkpoint(population_state, world=world, curiosity_consumed=curiosity_consumed)
        viewer_curriculum: CurriculumManager = build_curriculum()
        viewer_curriculum.initialize_population(self.population.num_agents)
        viewer_curriculum.validate_checkpoint_state(checkpoint["curriculum_state"])
        # Check the persistent rows in their source shape.
        self.env.vfs_registry.project_persistent_rows(checkpoint["vfs_persistent_state"], producer_rows=tuple(range(self.env.num_agents)))
        curiosity = None
        if not held_out:
            # Built off-side from the loaded publication; training state is only read.
            curiosity = self._serving_curiosity(source_bank=population_state["exploration_state"]["bank"])
        return _CheckedSave(boundary, world, stage, viewer_curriculum, curiosity)

    def _serve_checkpoint(
        self, latest: CheckpointRef, checked: _CheckedSave, *, checkpoint: dict[str, Any], held_out: bool
    ) -> dict[str, Any]:
        """Put a checked publication in use. Anything that fails from here on is a fault of the server."""
        population_state = checkpoint["population_state"]
        viewer_curriculum, serving_curiosity = checked.curriculum, checked.curiosity
        if held_out:
            # Neither the persistent rows nor the checkpoint's episode cursors belong to
            # the experiment's held-out worlds.
            self._start_held_out_worlds()
            assert self.curriculum is not None
            viewer_curriculum = self.curriculum
            serving_curiosity = self._serving_curiosity(source_bank=population_state["exploration_state"]["bank"])
        assert self.env is not None and self.population is not None and serving_curiosity is not None
        if not held_out:
            self.env.install_view(kind=checked.boundary["kind"], world=checked.world, persistent=checkpoint["vfs_persistent_state"])
            # Held-out worlds have no stage until the evaluation names one.
            if checked.stage is not None:
                self.env.select_practice_stage(checked.stage)
        self._bind_serving_curiosity(serving_curiosity)
        self.population.q_network.load_state_dict(population_state["q_network"])

        configure_policy(self.population.q_network, self.evaluation_view.policy_mode)
        self.curriculum = viewer_curriculum
        self.population.curriculum = viewer_curriculum
        self.checkpoint_sequence = latest.sequence
        self.current_checkpoint_sha256 = latest.sha256
        epsilon = checkpoint["epsilon"]
        logger.info("Loaded canonical checkpoint epsilon: %.3f", epsilon)

        # Update tracking
        self.current_checkpoint_path = latest.path
        self.current_checkpoint_episode = latest.next_episode
        self.current_epsilon = epsilon
        self.current_optimizer_updates = population_state["clock_ledger"]["optimizer_updates"]
        for log in self._logs.values():
            log.superseded = True
        self._logs = {}

        return {
            "type": "model_loaded",
            "model": latest.path.stem,
            "episode": latest.next_episode,
            "checkpoint_sequence": latest.sequence,
            "source_run_id": self.source_run_id,
            "total_episodes": self.total_episodes,
            "epsilon": epsilon,
            "message": f"Loaded model from episode {latest.next_episode}",
        }

    async def websocket_endpoint(self, websocket: WebSocket):
        """WebSocket endpoint for client connections.

        CORS does not cover the WebSocket handshake, so the origin list is enforced here too: a
        browser page from an unlisted origin is refused before accept (close code 1008). A client
        that sends no ``Origin`` header is not a browser page (scripts, tests) and is admitted.
        """
        origin = websocket.headers.get("origin")
        if origin is not None and origin not in self.allowed_origins:
            logger.warning("Refused WebSocket connection from unlisted origin %r", origin)
            await websocket.close(code=1008)
            return
        if self._stopping is not None:
            await websocket.close(code=1001)
            return
        connection = asyncio.current_task()
        assert connection is not None
        self._connections.add(connection)
        connection.add_done_callback(self._connections.discard)
        await websocket.accept()
        session = ViewerSession(
            websocket,
            describe=self._describe,
            renew=self._renew,
            audience=self._audience,
            refusal=self._refusal,
            delay=self.step_delay,
        )
        self.clients.add(session)
        logger.info(f"Client connected. Total clients: {len(self.clients)}")
        first = self._first_source()
        if first is not None:
            session.follow(first[0], *first[1])
        session.post(self._connected_message())
        if self._refused_save is not None:
            session.post(self._refused_save_message(self._refused_save))
        if self._stopping is not None:
            session.finish(self._stopping)
        tasks = {asyncio.create_task(session.run()), asyncio.create_task(self._receive(websocket, session))}
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                error = task.exception()
                if error is not None and not isinstance(error, WebSocketDisconnect):
                    logger.error("Viewer connection failed", exc_info=error)
                    with suppress(RuntimeError, WebSocketDisconnect):
                        await websocket.close(code=1011)
            if self._stopping is not None:
                # The client may have left first.
                with suppress(RuntimeError, WebSocketDisconnect):
                    await websocket.close(code=1001, reason="The viewer has stopped.")
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.clients.discard(session)
            session.close()
            logger.info(f"Client removed. Total clients: {len(self.clients)}")

    async def drain(self, seconds: float) -> None:
        """Tell every connection what is known already and close it properly, within ``seconds`` in all.

        A client that does not read is left as it is. It delays neither the others nor the return.
        """
        # The last quarter is for closing.
        self._stopping = asyncio.get_running_loop().time() + 0.75 * seconds
        for session in self.clients:
            session.finish(self._stopping)
        if self._connections:
            await asyncio.wait(self._connections, timeout=seconds)

    async def _receive(self, websocket: WebSocket, session: ViewerSession) -> None:
        """Carry out one connection's commands until it disconnects."""
        while True:
            await session.room()
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                return
            command: object = None
            try:
                data = parse_command(frame_text(message))
                command = data.get("command")
                await self._handle_command(session, data)
            except CommandRefusedError as error:
                session.refuse(error)
            except (OSError, RuntimeError, ValueError) as error:
                logger.warning("Command %r failed", command, exc_info=error)
                session.refuse(CommandRefusedError(command, str(error), private=True))

    def _connected_message(self) -> Message:
        """The served pack's static description. Before a world is loaded there is no action space to describe."""
        return {
            "type": "connected",
            "checkpoint": self.current_checkpoint_path.stem if self.current_checkpoint_path else None,
            "checkpoint_episode": self.current_checkpoint_episode,
            "total_episodes": self.total_episodes,
            "epsilon": self.current_epsilon,
            "auto_checkpoint_mode": self.auto_checkpoint_mode,
            "substrate": self._build_substrate_metadata(),
            "action_labels": {} if self.env is None else self.env.get_action_label_names(),  # A pack may rename these
            "action_names": {} if self.env is None else self.env.get_action_names(),  # Canonical
            **self._build_observer_metadata(),
        }

    def _audience(self, message: Message) -> Message:
        """The message as this launch's view may read it."""
        if self.view == "operator":
            return message
        if self.viewed is None:
            raise RuntimeError("A participant can watch only a loaded world")
        return ParticipantView(self.viewed, self.watch_world)(message)

    def _refusal(self, error: CommandRefusedError) -> Message:
        reason = str(error)
        if error.private and self.view != "operator":
            reason = "The server could not do this. Ask the operator for the reason."
        command: str | None = None
        if isinstance(error.command, str):
            command = error.command
        return {"type": "refused", "command": command, "reason": reason}

    async def _handle_command(self, session: ViewerSession, data: dict[str, Any]) -> None:
        """Carry out one command. All but the last two change only this connection."""
        command = data.get("command")
        if not isinstance(command, str) or not command:
            raise CommandRefusedError(command, "WebSocket payload requires a non-empty string 'command' field.", private=False)
        if command == "follow":
            await self._follow(session, data)
        elif command == "pause":
            session.pause()
        elif command == "resume":
            session.resume()
        elif command == "step":
            session.step()
        elif command == "seek":
            cursor = data.get("cursor")
            if type(cursor) is not int:
                raise CommandRefusedError(command, f"seek requires an integer 'cursor', got {_json_kind(cursor)}.", private=False)
            session.seek(cursor)
        elif command == "speed":
            value = data.get("value")
            if isinstance(value, bool) or not isinstance(value, int | float) or not 0 < value <= MAX_SPEED:
                raise CommandRefusedError(command, f"speed requires a positive number 'value' of at most {MAX_SPEED:g}.", private=False)
            session.set_speed(float(value))
        elif command == "list_recordings":
            session.post(await asyncio.to_thread(self._recordings_message, data))
        elif command == "refresh_checkpoint":
            async with self._episode_lock:
                loaded = await self._load_next_checkpoint()
            logger.info("New checkpoint loaded" if loaded else "No new checkpoint available")
            if isinstance(session.source, RecordingSource):
                session.follow(self._play_log(session.source.world_id))
        elif command == "toggle_auto_checkpoint":
            self.auto_checkpoint_mode = not self.auto_checkpoint_mode
            logger.info(f"Auto checkpoint mode {'enabled' if self.auto_checkpoint_mode else 'disabled'}")
            await self._broadcast_to_clients({"type": "auto_checkpoint_mode", "enabled": self.auto_checkpoint_mode})
        else:
            raise CommandRefusedError(command, f"Unknown WebSocket command {command!r}.", private=False)

    # Sources

    def _describe(self, source: Source, layout: Layout | None) -> Message:
        """The operator's ``source`` message, without the connection's own playback state."""
        assert self.viewed is not None
        first, latest = source.range()
        return {
            "type": "source",
            "source_id": source.source_id,
            "kind": source.kind,
            "run_id": self.source_run_id,
            "level": self.level_name,
            "world_id": source.world_id,
            "lane": source.lane,
            "view": self.view,
            "withheld": False,
            "worlds": list(self.world_roster.world_ids),
            "offers": self.viewed.offers(layout),
            "dependencies": self.viewed.dependencies,
            "retained_range": None if latest < first else {"first": first, "last": latest},
            "ended": source.ended(),
        }

    def _first_source(self) -> tuple[Source, list[Message]] | None:
        """Training while it is running, and otherwise policy play."""
        if self.viewed is None:
            return None
        return self._running_training() or (self._play_log(self.watch_world), [])

    def _running_training(self) -> tuple[TrainingSource, list[Message]] | None:
        """A new reader of the running trainer's feed, if this view may follow it. Asking again costs no new reader."""
        if self._feed is None:
            return None
        try:
            feed = self._feed.reader()
        except OSError, ValueError:
            return None
        if feed.end() is not None or (feed.identity.run_id, feed.identity.level) != (self.source_run_id, self.level_name):
            return None
        if self.view != "operator" and feed.identity.world_id != self.watch_world:
            return None
        try:
            return self._open_training()
        except CommandRefusedError:
            return None

    def _renew(self, session: ViewerSession) -> tuple[Source, list[Message]] | None:
        """The source that has taken the place of this connection's one, if any."""
        source = session.source
        if isinstance(source, PlayLog):
            if not session.chosen and (training := self._running_training()) is not None:
                return training
            return (self._play_log(source.world_id), []) if source.superseded else None
        if isinstance(source, TrainingSource) and source.succeeded():
            renewed = self._running_training()
            if renewed is not None:
                follower, history = renewed
                follower.carry(source, settled=[message["attempt"] for message in history if message["type"] == "status"])
            return renewed
        return None

    def _open_training(self) -> tuple[TrainingSource, list[Message]]:
        """This connection's own reader of the training feed, and the withdrawn attempts from the run's history."""
        assert self.viewed is not None
        if self.source_db_path is None or self._feed is None:
            raise CommandRefusedError(
                "follow", "Training cannot be followed: this viewer was launched without the run's metrics database.", private=True
            )
        try:
            reader = FeedReader(feed_path(self.source_db_path))
        except FileNotFoundError:
            raise CommandRefusedError(
                "follow", "Training cannot be followed: the run writes no feed. Launch training with --watch-world.", private=True
            ) from None
        except (OSError, ValueError) as error:
            raise CommandRefusedError("follow", f"Training cannot be followed: {error}", private=True) from None
        identity = reader.identity
        if (identity.run_id, identity.level) != (self.source_run_id, self.level_name):
            reader.close()
            raise CommandRefusedError("follow", "Training cannot be followed: the feed belongs to another run or level.", private=True)
        source = TrainingSource(reader, self.viewed, _RunHistory(self.source_db_path, self._feed))
        try:
            withdrawn = read_withdrawn_attempts(self.source_db_path, limit=_WITHDRAWN_TOLD + 1)
        except (OSError, ValueError) as error:
            logger.warning("Could not read the attempt history: %s", error)
            withdrawn = ()
        history = []
        if len(withdrawn) > _WITHDRAWN_TOLD:
            history.append(gap(source, None, None, "earlier withdrawn attempts are not listed"))
        for attempt in withdrawn[-_WITHDRAWN_TOLD:]:
            # Without cursors: this source may never have held the attempt's decisions.
            history.append(
                attempt_status(
                    source.source_id,
                    attempt.attempt_id,
                    "withdrawn",
                    world_episode=attempt.world_episodes[source.lane],
                    reason=attempt.reason,
                    cursors=None,
                    totals=None,
                )
            )
        return source, history

    async def _follow(self, session: ViewerSession, data: Mapping[str, Any]) -> None:
        kind, world_id = data.get("kind"), data.get("world_id")
        if kind not in ("training", "checkpoint", "fresh_policy", "recording"):
            raise CommandRefusedError(
                "follow", f"follow 'kind' must be training, checkpoint, fresh_policy or recording, got {json.dumps(kind)}.", private=False
            )
        if not isinstance(world_id, str):
            raise CommandRefusedError("follow", f"follow requires a 'world_id' string, got {_json_kind(world_id)}.", private=False)
        if self.viewed is None:
            raise CommandRefusedError("follow", "The viewer has not loaded a world yet.", private=False)
        if self.view != "operator" and world_id != self.watch_world:
            raise CommandRefusedError("follow", f"This view follows only world {self.watch_world!r}.", private=False)
        if kind != "recording" and world_id not in self.world_roster.world_ids:
            raise CommandRefusedError("follow", f"This run has no world {world_id!r}.", private=False)
        history: list[Message] = []
        source: Source
        if kind == "training":
            source, history = self._follow_training(session, world_id)
        elif kind == "recording":
            source = await asyncio.to_thread(self._open_recording, data.get("episode"), world_id)
        else:
            if kind == "checkpoint" and self.current_checkpoint_path is None:
                # Policy play looks for a save only between its own episodes, and nobody may be watching any.
                async with self._episode_lock:
                    await self._load_next_checkpoint()
            served = self._play_kind()
            if kind != served:
                reason = "The viewer has loaded a save and no longer has the fresh policy."
                if served == "fresh_policy":
                    reason = "No save has been published yet. The viewer plays the fresh policy."
                    if self._refused_save is not None:
                        reason = "The latest save cannot be served. The viewer plays the fresh policy."
                raise CommandRefusedError("follow", reason, private=False)
            source = self._play_log(world_id)
        session.chosen = True
        session.follow(source, *history)
        if isinstance(source, PlayLog):
            self._make_way(source)

    def _follow_training(self, session: ViewerSession, world_id: str) -> tuple[TrainingSource, list[Message]]:
        source, history = self._open_training()
        assert self.source_db_path is not None
        current = source.world_id
        try:
            if current == world_id:
                cancel_request(self.source_db_path)
                return source, history
            if self.view != "operator":
                raise CommandRefusedError("follow", f"Training does not show world {world_id!r} now.", private=False)
            ended = source.ended()
            if ended is not None:
                state = "Training has ended"
                if ended == "unrecorded":
                    state = "Training is no longer recorded"
                raise CommandRefusedError("follow", f"{state}. Its feed shows world {current!r}.", private=False)
            others = (client for client in self.clients if client is not session)
            if any(isinstance(client.source, TrainingSource) and client.source.source_id == source.source_id for client in others):
                raise CommandRefusedError(
                    "follow", f"Another connection is following world {current!r}. Training shows one world at a time.", private=False
                )
            # The trainer changes at its next batch. This connection sees the new source when it does.
            request_world(self.source_db_path, world_id)
            return source, history
        except BaseException:
            source.close()
            raise

    def _play_kind(self) -> Literal["checkpoint", "fresh_policy"]:
        return "fresh_policy" if self.current_checkpoint_path is None else "checkpoint"

    def _play_log(self, world_id: str) -> PlayLog:
        if world_id not in self._logs:
            lane = self.world_roster.world_ids.index(world_id)
            self._logs[world_id] = PlayLog(
                self._play_kind(), f"play-{os.urandom(8).hex()}", world_id, lane, self._play, limit=self._play_log_bytes
            )
        return self._logs[world_id]

    def _make_way(self, log: PlayLog) -> None:
        """Start a new episode for a world that the open one does not show, unless somebody watches that one."""
        served = self._served
        if served is not None and log.lane not in served.lanes and self._watched_lanes().isdisjoint(served.lanes):
            self._abandon_served_episode()

    def _watched_lanes(self) -> set[int]:
        return {client.source.lane for client in self.clients if isinstance(client.source, PlayLog)}

    async def _play(self, log: PlayLog, cursor: int) -> None:
        """Play until ``log`` holds ``cursor``. A world joining an open episode is shown from the next one."""
        async with self._episode_lock:
            while not log.superseded and log.range()[1] < cursor:
                try:
                    if self._served is None:
                        if self.auto_checkpoint_mode and await self._load_next_checkpoint():
                            return
                        self._begin_served_episode(self._watched_lanes() | {log.lane})
                    self._advance_served_episode()
                except (OSError, RuntimeError, ValueError) as error:
                    logger.exception("Policy play stopped")
                    self._abandon_served_episode()
                    raise CommandRefusedError(None, f"Policy play stopped: {error}", private=True) from error
                await asyncio.sleep(0)

    def _abandon_served_episode(self) -> None:
        """Close an open viewer episode without completing it (pause, failure or a new reset)."""
        self._served = None
        if self.env is not None and self.env.world_phase == "viewer-active":
            self.env.end_viewer_episode()

    def _select_viewer_actions(self, population: VectorizedPopulation, env: ViewerWorld) -> torch.Tensor:
        # The rollout replaces both tensors before checking action legality.
        # Keep their previous references until the stream commits the choice.
        hidden, scores = population.rollout_hidden, population.last_selected_q_values
        try:
            with self.decision_stream.activate(env.vfs_randomness.context, ~env.dones & ~population.episode_completed):
                return population.select_epsilon_greedy_actions(env, self.evaluation_view.epsilon)
        except BaseException:
            population.rollout_hidden, population.last_selected_q_values = hidden, scores
            raise

    def _begin_served_episode(self, lanes: Collection[int]) -> Message:
        """Reset the viewer population once and return the ``episode_start`` message of the first of the shown ``lanes``."""
        if self.compiled_universe is None or self.env is None or self.population is None or self.curriculum is None:
            raise RuntimeError("Live inference requires initialized serving components")
        if self._served is not None:
            raise RuntimeError("A served episode is already open")
        env, population = self.env, self.population
        policy_mode, max_steps = self.evaluation_view.policy_mode, self.evaluation_view.episode_cap
        self.current_episode += 1
        self._require_serving_curiosity()
        population.current_obs = env.begin_viewer_episode()
        for index in range(population.num_agents):
            population._reset_hidden_state(index)
            population.runtime_registry.set_epsilon(agent_idx=index, epsilon=self.evaluation_view.epsilon)

        # Sync curriculum metrics to runtime registry
        population._sync_curriculum_metrics()
        episode_telemetry = self._build_agent_telemetry()
        shown = tuple(sorted(set(lanes)))
        epsilon_snapshot = self.evaluation_view.epsilon
        agents = episode_telemetry["agents"]
        env.requirement_observer = None
        self._served = _ServedEpisode(
            policy_mode=policy_mode,
            max_steps=max_steps,
            agents=agents,
            attempt=os.urandom(16).hex(),
            lanes=shown,
            ledgers={lane: RunningLedger() for lane in shown},
            captures={},
            reasons={},
            offers={},
            steps=0,
        )

        # Episode start with curriculum info and substrate metadata
        start = {
            "type": "episode_start",
            "policy_mode": policy_mode,
            "evaluation_view": self.evaluation_view.to_dict(),
            "source_run_id": self.source_run_id,
            "level": self.level_name,
            "world_ids": list(env.world_ids),
            **self._require_serving_curiosity().describe(),
            "world_episode_seqs": list(env.vfs_random_state()["world_episode_seqs"]),
            "decision_stream": {"seed": self.evaluation_view.seed, "decisions": self.decision_stream.decisions},
            "randomness": policy_randomness(
                policy_mode, simulation_seed=env.vfs_randomness.context.training_seed, policy_seed=self.evaluation_view.seed
            ),
            "checkpoint_sequence": self.checkpoint_sequence,
            "checkpoint_epsilon": self.current_epsilon,
            "episode_cap": max_steps,
            "episode": self.current_episode,
            "checkpoint": self.current_checkpoint_path.stem if self.current_checkpoint_path else "None",
            "checkpoint_episode": self.current_checkpoint_episode,
            "total_episodes": self.total_episodes,
            "epsilon": epsilon_snapshot,
            "telemetry": episode_telemetry,
            "substrate": self._build_substrate_metadata(),
        }
        messages = [
            self._play_log(env.world_ids[lane]).note({**start, "curriculum_stage": int(agents[lane]["curriculum_stage"])}) for lane in shown
        ]
        return messages[0]

    def _served_decision(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Select every world's action once and step the open episode: ``(actions, q_values, rewards, dones, info)``."""
        served, env, population = self._served, self.env, self.population
        if served is None or env is None or population is None:
            raise RuntimeError("No served episode is open; reset first")
        actions = self._select_viewer_actions(population, env)

        # Q-values for display: recorded by the selector above. A fallback
        # forward here would advance the rollout hidden state a second time
        # per step (a double advance) - raise instead.
        q_values = population.last_selected_q_values
        if q_values is None:
            raise RuntimeError(
                "select_epsilon_greedy_actions recorded no Q-values; refusing a display "
                "fallback forward (it would double-advance the rollout hidden state)"
            )

        next_obs, rewards, dones, info = env.step_viewer_episode(actions)
        population.current_obs = next_obs
        return actions, q_values, rewards, dones, info

    def _capture_entry(self, served: _ServedEpisode, env: ViewerWorld, population: VectorizedPopulation) -> list[DecisionCapture]:
        """Take the shown worlds' entry readings before the step replaces them."""
        if not served.captures:
            served.captures = {lane: DecisionCapture(env, lane) for lane in served.lanes}
            for capture in served.captures.values():
                capture.begin()

            def refuse(name: str, resolving: torch.Tensor, held: torch.Tensor) -> None:
                for capture in served.captures.values():
                    if not capture.done:
                        capture.refuse(name, resolving, held)

            env.requirement_observer = refuse
        live = [capture for capture in served.captures.values() if not capture.done]
        epsilon = torch.full((env.num_agents,), self.evaluation_view.epsilon, device=env.device)
        for capture in live:
            capture.enter(observations=population.current_obs, epsilon=epsilon, optimizer_updates=self.current_optimizer_updates)
        return live

    def _advance_served_episode(self) -> list[Message]:
        """Take one decision in the open episode. Return the shown worlds' ``state_update`` messages and, at its end,
        their ``episode_end``."""
        served, env, population = self._served, self.env, self.population
        if served is None or env is None or population is None or self.viewed is None:
            raise RuntimeError("No served episode is open; reset first")
        captures = self._capture_entry(served, env, population)
        actions, q_values, rewards, dones, info = self._served_decision()
        served.steps += 1
        updates: list[tuple[int, Message, Layout]] = []
        metric = self.evaluation_view.reward_metric
        for capture in captures:
            lane = capture.lane
            record = capture.leave(
                actions=actions, q_values=q_values[lane], rewards=rewards, observations=population.current_obs, dones=dones, info=info
            )
            served.offers[lane] = list(record["offers"])
            components, ledger = record["components"], served.ledgers[lane]
            ledger.add(
                (record["reward"], components["extrinsic"], components["intrinsic"], components["shaping"], components["adjustment"])
            )
            total, totals = self._reward_totals(ledger)
            if capture.done:
                served.reasons[lane] = "authored_terminal"
            elif served.steps >= served.max_steps:
                served.reasons[lane] = "cap"
            update = self.viewed.decision(
                record,
                run_id=self.source_run_id,
                attempt=served.attempt,
                status="observed",
                stage=int(served.agents[lane]["curriculum_stage"]),
            )
            # The viewer displays the selected metric. The delivered ledger is separate.
            update.update(
                reward_metric=metric,
                step_reward=record["reward"] if metric == "total" else components[metric],
                cumulative_reward=total if metric == "total" else totals[metric],
                completion_reason=served.reasons.get(lane),
                checkpoint_sequence=self.checkpoint_sequence,
                checkpoint_episode=self.current_checkpoint_episode,
                total_episodes=self.total_episodes,
            )
            update["temporal"]["lifetime_progress"] = served.steps / served.max_steps
            updates.append((lane, update, record["layout"]))

        finished = set(served.reasons) == set(served.lanes)
        measurements = None
        if finished:
            measurements = measure_episode(env.level, env, self._endings(served, env))
        messages = []
        for lane, update, layout in updates:
            if measurements is not None:
                update["measurements"] = measurements.for_lane(lane)
            messages.append(self._play_log(env.world_ids[lane]).append(update, layout))
        if finished:
            ends = [
                self._episode_end(served, env, lane, None if measurements is None else measurements.for_lane(lane)) for lane in served.lanes
            ]
            messages += [self._play_log(env.world_ids[lane]).note(end) for lane, end in zip(served.lanes, ends, strict=True)]
            self._abandon_served_episode()
            logger.info(f"Episode {self.current_episode} complete: {served.steps} steps")
        return messages

    @staticmethod
    def _reward_totals(ledger: RunningLedger) -> tuple[float, dict[str, float]]:
        total, extrinsic, intrinsic, shaping, adjustment = ledger.totals
        composition = derive_composition(total, extrinsic, intrinsic, shaping, adjustment)
        return total, dict(zip(REWARD_COMPONENTS, (extrinsic, intrinsic, shaping, adjustment, composition), strict=True))

    @staticmethod
    def _endings(served: _ServedEpisode, env: ViewerWorld) -> list[WorldEnding]:
        """How each world ended. A world that is not shown can be cut before its own end."""
        endings = []
        for lane, (world_id, duration) in enumerate(zip(env.world_ids, env.step_counts.tolist(), strict=True)):
            events = env.events_for_lane(lane, steps=duration)
            selected = None
            if events:
                selected = events[-1]["terminal_id"]
            closure: CompletionReason
            if selected is not None:
                closure = "authored_terminal"
            elif duration >= served.max_steps:
                closure = "cap"
            else:
                closure = "shutdown"
            endings.append(WorldEnding(world_id, closure, selected, duration))
        return endings

    def _episode_end(self, served: _ServedEpisode, env: ViewerWorld, lane: int, measurements: Any) -> Message:
        assert self.viewed is not None
        metric, steps = self.evaluation_view.reward_metric, served.ledgers[lane].rows
        total, totals = self._reward_totals(served.ledgers[lane])
        telemetry = self._build_agent_telemetry()
        ticks = [{"name": offer["name"], "count": offer["interaction_ticks"]} for offer in served.offers[lane]]
        return {
            "type": "episode_end",
            "evaluation_identity": self.evaluation_view.evaluation_identity,
            "checkpoint_sequence": self.checkpoint_sequence,
            "episode": self.current_episode,
            "steps": steps,
            "total_reward": total,
            "reward_metric": metric,
            "reward_metric_total": total if metric == "total" else totals[metric],
            **{f"{name}_reward": value for name, value in totals.items()},
            "reason": served.reasons[lane],
            "terminal_id": env.terminal_for_lane(lane),
            "measurements": measurements,
            "events": list(env.events_for_lane(lane, steps=steps)),
            "checkpoint": self.current_checkpoint_path.stem if self.current_checkpoint_path else None,
            "checkpoint_episode": self.current_checkpoint_episode,
            "total_episodes": self.total_episodes,
            "epsilon": self.evaluation_view.epsilon,
            "curriculum_stage": int(telemetry["agents"][lane]["curriculum_stage"]),
            "telemetry": telemetry,
            "affordance_stats": sorted(ticks, key=lambda row: row["count"], reverse=True),
            "final_meters": self.viewed.meter_values(env.vfs_registry.agent_state()[lane].tolist()),
            "agent_age": steps,
            "lifetime_progress": steps / served.max_steps,
        }

    async def _broadcast_to_clients(self, message: Message) -> None:
        """Give every connection news that concerns all of them. Each delivers it when its client reads."""
        for client in self.clients:
            client.announce(message)

    # Recordings

    def _require_replay_source(self, command: str) -> tuple[Path, Path]:
        """The run's metrics database and the base its recording locators are relative to.

        The source database's run sink binding names the run's admitted recording roots. Every
        root is a locator under the run's checkpoint namespace, and every recording index row's
        ``file_path`` is relative to that namespace, so one base serves all of the run's roots.
        Read per request: a run still training may bind its first root after the viewer starts.
        """
        if self.source_db_path is None:
            raise CommandRefusedError(
                command,
                "Replay is not available: this viewer was launched without the run's metrics database "
                "(--source-db), which records where the run's recordings live.",
                private=True,
            )
        try:
            roots = read_recording_roots(self.source_db_path)
        except (OSError, ValueError) as error:
            raise CommandRefusedError(command, f"Replay is not available: {error}", private=True) from None
        if not roots:
            raise CommandRefusedError(
                command,
                f"Replay is not available: run {self.source_run_id!r} has no recording root in {self.source_db_path}; "
                "it was trained without run.envelope.recording.",
                private=True,
            )
        return self.source_db_path, run_directory(self.checkpoint_dir.absolute(), self.source_run_id)

    def _replay_lane(self, source: tuple[Path, Path], lane: int) -> ReplayManager:
        """A replay reader for one recorded lane of the served run."""
        database, recordings = source
        return ReplayManager(database, recordings, run_id=self.source_run_id, lane=lane)

    def _recorded_lanes(self, source: tuple[Path, Path]) -> list[int]:
        """The lanes the served run recorded, from its recording index."""
        return sorted({row["lane"] for row in read_scoped_recordings(source[0], run_id=self.source_run_id, lane=None)})

    def _open_recording(self, episode: object, world_id: str) -> RecordingSource:
        """Read and verify one recording, named by its episode and world."""
        assert self.viewed is not None and self.env is not None
        if type(episode) is not int or episode < 0:
            raise CommandRefusedError(
                "follow", f"Following a recording requires a nonnegative integer 'episode', got {json.dumps(episode)}.", private=False
            )
        source = self._require_replay_source("follow")
        rows = read_scoped_recordings(source[0], run_id=self.source_run_id, lane=None)
        lanes = [row["lane"] for row in rows if row["episode_id"] == episode and json.loads(row["metadata_json"])["world_id"] == world_id]
        if len(lanes) != 1:
            found = "no recording"
            if lanes:
                found = f"{len(lanes)} recordings"
            raise CommandRefusedError("follow", f"This run has {found} of episode {episode} in world {world_id!r}.", private=False)
        try:
            recording = self._replay_lane(source, lanes[0]).read_episode(episode)
        except UnsupportedRecordingFormatError as error:
            raise CommandRefusedError("follow", str(error), private=True) from None
        if recording is None:
            raise CommandRefusedError("follow", f"The recording of episode {episode} in {world_id!r} could not be verified.", private=False)
        recorded, served = recording["metadata"]["substrate"], self.viewed.substrate
        if recorded != served:
            raise CommandRefusedError(
                "follow", f"Episode {episode} arena {recorded} does not match the served arena {served}.", private=True
            )
        standing = [
            attempt
            for attempt in read_attempt_history(source[0], limit=None)
            if attempt.batch_episode == episode and attempt.status != "withdrawn"
        ]
        return RecordingSource(
            recording,
            self.viewed,
            space=self.env.substrate,
            run_id=self.source_run_id,
            world_id=world_id,
            lane=lanes[0],
            attempt=standing[0].attempt_id if standing else None,
            status=decision_status(standing[0].status) if standing else "accepted",
        )

    def _recordings_message(self, data: Mapping[str, Any]) -> Message:
        """The served run's recordings of every world it recorded, newest episode first."""
        command = "list_recordings"
        filters = _recording_filters(data, self.view)
        source = self._require_replay_source(command)
        try:
            lanes = self._recorded_lanes(source)
            if self.view != "operator":
                lanes = [lane for lane in lanes if self.world_roster.world_ids[lane] == self.watch_world]
            recordings = [row for lane in lanes for row in self._replay_lane(source, lane).list_recordings(**filters)]
        except UnsupportedRecordingFormatError as exc:
            raise CommandRefusedError(command, str(exc), private=True) from None
        except (OSError, ValueError) as exc:
            logger.warning("Could not list selected recordings: %s", exc)
            raise CommandRefusedError(command, "Selected recording history could not be verified", private=False) from None
        recordings.sort(key=lambda row: (-row["episode_id"], row["lane"]))
        return {"type": "recordings_list", "recordings": recordings[: filters["limit"]]}


def run_server(
    checkpoint_dir: str = "checkpoints",
    port: int = 8766,
    step_delay: float = 0.2,
    total_episodes: int | None = None,
    config_dir: str | None = None,
    level_name: str | None = None,
    *,
    source_db_path: Path | str,
    run_seed: int | None,
    viewer_overrides: Mapping[str, object] | None = None,
    host: str = LOOPBACK_HOST,
    extra_origins: Sequence[str] = (),
    view: View = "operator",
    watch_world: str | None = None,
):
    """Run live inference server; replay serves the recordings ``source_db_path`` binds.

    Args:
        checkpoint_dir: Directory containing training checkpoints
        port: WebSocket port
        step_delay: Delay between steps in seconds
        total_episodes: Expected total training episodes
        config_dir: Config directory (compiled universe source)
        level_name: Explicit level to run
        source_db_path: The run's metrics database (checkpoint identity, recording index and roots)
        run_seed: The seed the run's training launch selected with ``--run-seed``, or None when
            it trained on the declared seed
        host: Interface to listen on; loopback unless a caller explicitly asks for another
        extra_origins: Browser origins allowed by CORS besides ``FRONTEND_DEV_ORIGINS``
        view: ``operator`` sends everything, ``participant`` only what the agent itself may know
        watch_world: World shown first, and the only one a participant can follow
    """
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")

    if config_dir is None:
        raise ValueError("config_dir is required for live inference. Provide the path to the config pack directory.")
    if level_name is None:
        raise ValueError("level_name is required for live inference. Provide the level to run.")

    source_run = read_training_run(Path(source_db_path))
    server = LiveInferenceServer(
        checkpoint_dir,
        world_roster=source_run.world_roster,
        source_run_id=source_run.run_id,
        viewer_overrides=viewer_overrides,
        source_db_path=source_db_path,
        level_name=level_name,
        port=port,
        step_delay=step_delay,
        total_episodes=total_episodes,
        config_dir=config_dir,
        extra_origins=extra_origins,
        view=view,
        watch_world=watch_world,
    )
    if run_seed is not None:
        server.select_run_seed(run_seed)

    logger.info("Starting live inference server on %s:%s", host, port)
    logger.info("Allowed origins: %s", ", ".join(server.allowed_origins))
    logger.info(f"Checkpoint directory: {checkpoint_dir}")
    logger.info("Step delay: %ss", step_delay)
    if config_dir:
        logger.info(f"Config directory: {config_dir}")
    logger.info(f"Connect Vue frontend to: ws://localhost:{port}/ws")

    uvicorn.run(server.app, host=host, port=port)


def _delay(text: str) -> float:
    seconds = float(text)
    if not 0 <= seconds < math.inf:
        raise argparse.ArgumentTypeError(f"{text} is not a number of seconds from 0 up")
    return seconds


def main(argv: Sequence[str] | None) -> None:
    """Command-line entry point: ``python -m townlet.demo.live_inference``."""

    parser = argparse.ArgumentParser(description="Watch checkpoints from a selected training run.")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--source-db", required=True, type=Path)
    parser.add_argument("--config", required=True)
    parser.add_argument("--level", required=True)
    parser.add_argument(
        "--run-seed",
        type=int,
        help="The seed the run's training launch selected with --run-seed (default: the level's declared run.identity.seed). "
        "The viewer builds its world before any checkpoint exists, so it is told the seed; each checkpoint verifies it.",
    )
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument(
        "--host",
        default=LOOPBACK_HOST,
        help=f"Interface to listen on (default {LOOPBACK_HOST}, loopback only). Pass 0.0.0.0 to listen on every interface.",
    )
    parser.add_argument(
        "--allow-origin",
        dest="allow_origins",
        action="append",
        default=[],
        metavar="ORIGIN",
        help=f"Add a browser origin to the CORS allow-list (repeatable). Always allowed: {', '.join(FRONTEND_DEV_ORIGINS)}.",
    )
    parser.add_argument(
        "--step-delay", type=_delay, default=0.2, metavar="SECONDS", help="time between decisions at speed 1 (default 0.2, 0 for no wait)"
    )
    parser.add_argument(
        "--view",
        choices=VIEWS,
        default="operator",
        help="Who watches: operator (everything, the default) or participant (only what the agent itself may know)",
    )
    parser.add_argument("--watch-world", help="World to show first, and the only one a participant can follow (default: the first)")
    parser.add_argument(
        "--episodes", type=int, help="Override the viewer's progress scale. By default it follows the recorded training launch."
    )
    parser.add_argument("--viewer-episode-cap", type=int)
    parser.add_argument("--viewer-seed", type=int)
    parser.add_argument("--viewer-epsilon", type=float)
    parser.add_argument("--viewer-policy-mode", choices=("greedy_eval", "mc_dropout"))
    parser.add_argument("--viewer-reward-metric", choices=get_args(RewardMetric))
    parser.add_argument("--viewer-curiosity-initialization", choices=("fresh", "source_snapshot"))
    parser.add_argument("--viewer-curiosity-update-policy", choices=("reward_statistics_only", "read_only", "local_learning"))
    parser.add_argument(
        "--viewer-curiosity-source-world-ids", nargs="+", help="per_world source_snapshot: one source world ID per viewer world, in order"
    )
    args = parser.parse_args(argv)
    if args.run_seed is not None and not 0 <= args.run_seed <= MAX_RUN_SEED:
        parser.error(f"--run-seed must be non-negative and at most {MAX_RUN_SEED}")
    if args.episodes is not None and not 0 <= args.episodes <= MAX_RUN_COUNT:
        parser.error(f"--episodes must be non-negative and at most {MAX_RUN_COUNT}")
    overrides = {key.removeprefix("viewer_"): value for key, value in vars(args).items() if key.startswith("viewer_") and value is not None}
    run_server(
        args.checkpoint_dir,
        args.port,
        args.step_delay,
        args.episodes,
        args.config,
        args.level,
        source_db_path=args.source_db,
        run_seed=args.run_seed,
        viewer_overrides=overrides,
        host=args.host,
        extra_origins=tuple(args.allow_origins),
        view=args.view,
        watch_world=args.watch_world,
    )


if __name__ == "__main__":
    main(None)
