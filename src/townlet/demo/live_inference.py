"""Live inference server for multi-day demo.

Runs inference on the latest checkpoint while training happens in background.
Provides step-by-step visualization at human-watchable speed.
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, get_args

import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from townlet.config.evaluation_config import RewardMetric
from townlet.config.exploration_policy import ExplorationRuntime, build_exploration
from townlet.config.run_config import MAX_RUN_COUNT, MAX_RUN_SEED
from townlet.config.world_roster import WorldRosterDeclaration, validate_world_snapshot
from townlet.curriculum.base import CurriculumManager
from townlet.curriculum.factory import build_curriculum
from townlet.demo.database import read_recording_roots, read_scoped_recordings, read_system_state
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
from townlet.demo.viewer_access import FRONTEND_DEV_ORIGINS, LOOPBACK_HOST, viewer_origins
from townlet.device import process_device
from townlet.environment.interaction import interaction_record
from townlet.environment.reward_ledger import RewardRow, accumulate_rows, derive_composition, reward_inputs_for_lane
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
from townlet.training.load_modes import CheckpointRef, check_run_id, load_changed_checkpoint, run_directory
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.compilers.terminals import event_record

logger = logging.getLogger(__name__)


# Evaluation protocol identity is separate from checkpoint identity.
LIVE_INFERENCE_SCHEMA_VERSION = "5.0.0"
_REWARD_CONTRIBUTORS = ("extrinsic", "intrinsic", "shaping", "adjustment")
_REWARD_COMPONENTS = (*_REWARD_CONTRIBUTORS, "composition")


class WebSocketCommandError(ValueError):
    """A client message the command protocol cannot accept.

    The endpoint answers it with an ``error`` frame naming the command and keeps the connection.
    """

    def __init__(self, command: object, message: str):
        super().__init__(message)
        self.command = command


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
        raise WebSocketCommandError(None, "WebSocket frames must be text carrying a JSON object; binary frames are not accepted.")
    return text


def parse_command(text: str) -> dict[str, Any]:
    """Decode one client frame into a command object, refusing anything that is not a JSON object."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise WebSocketCommandError(None, f"WebSocket payload is not JSON: {error}") from None
    if not isinstance(data, dict):
        raise WebSocketCommandError(None, f"WebSocket payload must be a JSON object, got {_json_kind(data)}.")
    return data


def _index_argument(command: str, data: Mapping[str, Any], key: str) -> int:
    """A required nonnegative integer argument of a replay command."""
    value = data.get(key)
    if type(value) is not int or value < 0:
        raise WebSocketCommandError(command, f"{command} requires a nonnegative integer {key!r}, got {json.dumps(value)}.")
    return value


_RECORDING_FILTERS = ("stage", "reason", "min_reward", "max_reward", "limit")


def _recording_filters(data: Mapping[str, Any]) -> dict[str, Any]:
    """Validate ``list_recordings`` filters; every filter is optional, and ``limit`` lists 100 rows unless given."""
    command = "list_recordings"
    filters = data.get("filters", {})
    if not isinstance(filters, dict):
        raise WebSocketCommandError(command, f"list_recordings 'filters' must be an object, got {_json_kind(filters)}.")
    unknown = sorted(set(filters) - set(_RECORDING_FILTERS))
    if unknown:
        raise WebSocketCommandError(command, f"list_recordings has no filter {unknown[0]!r}; filters are {', '.join(_RECORDING_FILTERS)}.")
    stage, reason = filters.get("stage"), filters.get("reason")
    if stage is not None and type(stage) is not int:
        raise WebSocketCommandError(command, f"list_recordings filter 'stage' must be an integer, got {_json_kind(stage)}.")
    if reason is not None and not isinstance(reason, str):
        raise WebSocketCommandError(command, f"list_recordings filter 'reason' must be a string, got {_json_kind(reason)}.")
    for key in ("min_reward", "max_reward"):
        bound = filters.get(key)
        if bound is not None and (isinstance(bound, bool) or not isinstance(bound, int | float)):
            raise WebSocketCommandError(command, f"list_recordings filter {key!r} must be a number, got {_json_kind(bound)}.")
    limit = filters.get("limit", 100)
    if type(limit) is not int or limit <= 0:
        raise WebSocketCommandError(command, "list_recordings filter 'limit' must be a positive integer.")
    selected = {"stage": stage, "reason": reason, "limit": limit}
    return {**selected, "min_reward": filters.get("min_reward"), "max_reward": filters.get("max_reward")}


@dataclass(slots=True)
class _ServedEpisode:
    """One open viewer episode: begun by exactly one population reset, advanced one decision at a time."""

    policy_mode: str
    max_steps: int
    agent_snapshot: dict[str, Any]
    reward_rows: list[RewardRow]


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
    """Runs inference on latest checkpoint with step-by-step WebSocket streaming.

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
    ):
        """Initialize live inference server.

        Args:
            checkpoint_dir: Directory containing training checkpoints
            level_name: Which level to run. Required.
            world_roster: World identities recorded for the selected run.
            port: WebSocket port
            step_delay: Delay between steps in seconds (0.2 = 5 steps/sec)
            total_episodes: Expected total episodes for training run (for progress gauge)
            config_dir: Optional config pack directory
            source_db_path: The run's metrics database. Replay reads the run's recording index and
                its admitted recording roots from it; without it replay is unavailable.
            extra_origins: Browser origins allowed by CORS besides ``FRONTEND_DEV_ORIGINS``
        """
        self.allowed_origins = viewer_origins(extra_origins)
        if not isinstance(world_roster, WorldRosterDeclaration):
            raise ValueError("live inference requires an explicit world roster")
        self.world_roster = world_roster
        self.source_run_id = check_run_id(source_run_id)
        self.viewer_overrides: dict[str, object] = {}
        if viewer_overrides is not None:
            self.viewer_overrides.update(viewer_overrides)
        self.evaluation_view: EvaluationRunView
        self.decision_stream: DecisionStream
        self.checkpoint_sequence: int | None = None
        self.current_checkpoint_sha256: str | None = None
        self.source_db_path: Path | None = None
        if source_db_path is not None:
            self.source_db_path = Path(source_db_path)
            run = read_training_run(self.source_db_path)
            if run.run_id != self.source_run_id or run.world_roster != self.world_roster:
                raise ValueError("Logical model source disagrees with the requested run or roster")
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
        self.clients: set[WebSocket] = set()

        # Current checkpoint tracking
        self.current_checkpoint_path: Path | None = None
        self.current_checkpoint_episode: int = 0
        self.current_epsilon: float = 0.0

        # Environment and agent
        self.env: ViewerWorld | None = None
        self.population: VectorizedPopulation | None = None
        self.curriculum: CurriculumManager | None = None
        self.exploration: ExplorationRuntime | None = None
        self.curiosity_bank: CuriosityBank | None = None
        self.serving_curiosity: ServingCuriosity | None = None

        # Episode state (live inference mode)
        self.is_running = False
        self._episode_lock = asyncio.Lock()
        self.current_episode = 0
        self.current_step = 0
        self._served: _ServedEpisode | None = None

        # Affordance interaction tracking (for UI display)
        self.affordance_interactions: dict[str, int] = {}  # {affordance_name: count}

        # Checkpoint auto-update mode
        self.auto_checkpoint_mode = False  # If true, automatically check for new checkpoints after each episode

        # Replay mode. A replay is selected by run, lane and episode from the source run's recording
        # index; ``replay_manager`` is the loaded replay's lane, ``None`` until one is loaded.
        self.mode: str = "inference"  # "inference" or "replay"
        self.replay_manager: ReplayManager | None = None
        self.replay_playing: bool = False
        self._replay_task: asyncio.Task[None] | None = None
        self._inference_task: asyncio.Task[None] | None = None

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

    def _bar_values(self, env: ViewerWorld) -> dict[str, float]:
        """World 0's value of each drawn variable, keyed by variable id, from the bar roster."""
        assert self.compiled_universe is not None
        state = env.vfs_registry.agent_state()[0].cpu().tolist()
        return {row["name"]: float(state[row["index"]]) for row in build_bar_roster(self.compiled_universe, env.level_name)}

    def _affordance_icon(self, name: str) -> str | None:
        """The declared icon for an affordance, or ``None`` when the pack declares none."""
        if self.compiled_universe is None or self.compiled_universe.presentation is None:
            return None
        entry = self.compiled_universe.presentation.affordances.get(name)
        return entry.icon if entry is not None else None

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
        self.is_running = False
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
        """Check for new checkpoints and load if available.

        Returns:
            True if a new checkpoint was loaded
        """
        async with self._episode_lock:
            return await self._load_latest_checkpoint()

    async def _load_latest_checkpoint(self) -> bool:
        changed = load_changed_checkpoint(
            self.checkpoint_dir, run_id=self.source_run_id, current=(self.current_checkpoint_path, self.current_checkpoint_sha256)
        )
        if changed is None:
            return False
        latest, checkpoint = changed
        await self._broadcast_to_clients(self._install_checkpoint(latest, checkpoint=checkpoint, held_out=False))
        return True

    def _start_held_out_worlds(self) -> None:
        """Start the declared experiment worlds from their own initial values and episode zero."""
        assert self.compiled_universe is not None
        compiled = self.compiled_universe
        self.world_roster = compiled.evaluation_worlds.world_roster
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
        """Validate the verified publication before replacing the served policy."""
        episode_num, latest_checkpoint = latest.next_episode, latest.path
        logger.info("Loading checkpoint %s (next episode %d)", latest_checkpoint.name, episode_num)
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
            raise ValueError(f"Cannot serve {latest_checkpoint.name}: {refusal} when starting the viewer.")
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
        population_state = checkpoint["population_state"]
        policy = self.compiled_universe.exploration_policy_for_level(self.level_name)
        curiosity_consumed = policy.strategy != "none" and self.evaluation_view.curiosity_initialization == "source_snapshot"
        self.population.validate_observer_checkpoint(population_state, world=world, curiosity_consumed=curiosity_consumed)
        viewer_curriculum: CurriculumManager = build_curriculum()
        viewer_curriculum.initialize_population(self.population.num_agents)
        viewer_curriculum.validate_checkpoint_state(checkpoint["curriculum_state"])
        if held_out:
            # Check the persistent rows in their source shape. Neither the rows nor the
            # checkpoint's episode cursors belong to the experiment's held-out worlds.
            self.env.vfs_registry.project_persistent_rows(
                checkpoint["vfs_persistent_state"], producer_rows=tuple(range(self.env.num_agents))
            )
            self._start_held_out_worlds()
            assert self.curriculum is not None and self.env is not None and self.population is not None
            viewer_curriculum = self.curriculum
        # Built off-side from the loaded publication; training state is only read.
        serving_curiosity = self._serving_curiosity(source_bank=population_state["exploration_state"]["bank"])
        if not held_out:
            self.env.install_view(kind=boundary["kind"], world=world, persistent=checkpoint["vfs_persistent_state"])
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
        self.current_checkpoint_path = latest_checkpoint
        self.current_checkpoint_episode = episode_num
        self.current_epsilon = epsilon

        return {
            "type": "model_loaded",
            "schema_version": LIVE_INFERENCE_SCHEMA_VERSION,
            "model": latest_checkpoint.stem,
            "episode": episode_num,
            "checkpoint_sequence": latest.sequence,
            "source_run_id": self.source_run_id,
            "total_episodes": self.total_episodes,
            "epsilon": epsilon,
            "message": f"Loaded model from episode {episode_num}",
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
        await websocket.accept()
        self.clients.add(websocket)
        logger.info(f"Client connected. Total clients: {len(self.clients)}")

        # Send connection message with substrate metadata and action labels
        # Before a world is loaded there is no action space to describe.
        action_labels: dict[int, str] = {}
        action_names: dict[int, str] = {}
        if self.env is not None:
            action_labels = self.env.get_action_label_names()
            action_names = self.env.get_action_names()
        await websocket.send_json(
            {
                "type": "connected",
                "schema_version": LIVE_INFERENCE_SCHEMA_VERSION,
                "message": "Connected to live inference server",
                "mode": self.mode,
                "checkpoint": self.current_checkpoint_path.stem if self.current_checkpoint_path else "None",
                "checkpoint_episode": self.current_checkpoint_episode,
                "total_episodes": self.total_episodes,
                "epsilon": self.current_epsilon,
                "auto_checkpoint_mode": self.auto_checkpoint_mode,
                "substrate": self._build_substrate_metadata(),
                "action_labels": action_labels,  # Display labels; a pack may rename them
                "action_names": action_names,  # Canonical names; the viewer keys engine actions on these
                **self._build_observer_metadata(),
            }
        )

        try:
            # Handle incoming commands
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    logger.info("Client disconnected")
                    break
                try:
                    await self._handle_command(websocket, parse_command(frame_text(message)))
                except WebSocketCommandError as error:
                    await websocket.send_json({"type": "error", "command": error.command, "message": str(error)})
        except WebSocketDisconnect:
            logger.info("Client disconnected")
        except Exception as e:
            logger.error(f"WebSocket error: {e}")
        finally:
            self.clients.discard(websocket)
            logger.info(f"Client removed. Total clients: {len(self.clients)}")

    async def _handle_command(self, websocket: WebSocket, data: dict):
        """Handle incoming WebSocket commands."""
        command = data.get("command")
        if not isinstance(command, str) or not command:
            raise WebSocketCommandError(command, "WebSocket payload requires a non-empty string 'command' field.")

        # Replay mode commands
        if command == "load_replay":
            await self._handle_load_replay(websocket, data)

        elif command == "list_recordings":
            await self._handle_list_recordings(websocket, data)

        elif command == "replay_control":
            await self._handle_replay_control(websocket, data)

        elif command == "leave_replay":
            if self.mode != "replay":
                raise WebSocketCommandError(command, "No replay is loaded; the viewer is already serving live inference.")
            await self._leave_replay()

        # Live inference mode commands
        elif command == "play":
            if self.mode == "replay":
                self._start_replay()
            else:
                self._start_inference()

        elif command == "pause":
            if self.mode == "replay":
                self.replay_playing = False
                logger.info("Paused replay playback")
            else:
                self.is_running = False
                logger.info("Paused inference loop")

        elif command == "step":
            # Run a single step
            if self.mode == "replay":
                await self._replay_single_step()
            else:
                if not self.is_running:
                    asyncio.create_task(self._run_single_episode())

        elif command == "reset":
            if self.mode == "replay":
                if self.replay_manager and self.replay_manager.is_loaded():
                    self.replay_manager.reset()
                    await self._send_replay_step()
                    logger.info("Reset replay to beginning")
            else:
                # Reset episode
                async with self._episode_lock:
                    self.current_episode = 0
                    self.current_step = 0
                logger.info("Reset episode counter")

        elif command == "refresh_checkpoint":
            # Load the latest checkpoint if it changed; either way, this returns the server to live inference.
            logger.info("Manual checkpoint refresh requested")
            checkpoint_loaded = await self._check_and_load_checkpoint()
            if checkpoint_loaded:
                logger.info("New checkpoint loaded")
            else:
                logger.info("No new checkpoint available")
            if self.mode == "replay":
                await self._leave_replay()

        elif command == "toggle_auto_checkpoint":
            # Toggle auto checkpoint mode
            self.auto_checkpoint_mode = not self.auto_checkpoint_mode
            status = "enabled" if self.auto_checkpoint_mode else "disabled"
            logger.info(f"Auto checkpoint mode {status}")
            # Broadcast mode change to all clients
            await self._broadcast_to_clients({"type": "auto_checkpoint_mode", "enabled": self.auto_checkpoint_mode})

        elif command == "set_speed":
            # Update step delay (convert speed multiplier to delay)
            # speed 1.0 = 0.2s delay (5 steps/sec)
            # speed 10.0 = 0.02s delay (50 steps/sec)
            speed = data.get("speed")
            if isinstance(speed, bool) or not isinstance(speed, int | float) or speed <= 0:
                raise WebSocketCommandError(command, "set_speed requires an explicit positive numeric 'speed' field.")
            self.step_delay = 0.2 / speed  # Inverse relationship
            logger.info(f"Speed set to {speed}x (delay: {self.step_delay:.3f}s)")

        else:
            raise WebSocketCommandError(command, f"Unknown WebSocket command {command!r}.")

    async def _leave_replay(self) -> None:
        """Return from replay to live inference, serving the installed checkpoint, and resume playing it."""
        self.replay_playing = False
        if self.replay_manager is not None:
            self.replay_manager.unload()
        self.mode = "inference"
        logger.info("Returned to live inference")
        await self._broadcast_to_clients(
            {
                "type": "mode_changed",
                "mode": self.mode,
                "checkpoint": self.current_checkpoint_path.stem if self.current_checkpoint_path else "None",
                "checkpoint_episode": self.current_checkpoint_episode,
            }
        )
        self._start_inference()

    def _start_inference(self) -> None:
        """Play live inference; a loop still winding down from a pause carries on rather than a second one starting."""
        self.is_running = True
        if self._inference_task is None or self._inference_task.done():
            self._inference_task = asyncio.create_task(self._run_inference_loop())
            logger.info("Started inference loop")

    def _start_replay(self) -> None:
        """Play the loaded replay; a loop still winding down from a pause carries on rather than a second one starting."""
        self.replay_playing = True
        if self._replay_task is None or self._replay_task.done():
            self._replay_task = asyncio.create_task(self._run_replay_loop())
            logger.info("Started replay playback")

    async def _run_inference_loop(self):
        """Main inference loop - runs episodes continuously."""
        logger.info("Inference loop started")

        while self.is_running:
            # Check for new checkpoint before each episode (if auto mode enabled)
            if self.auto_checkpoint_mode:
                await self._check_and_load_checkpoint()

            # Run one inference episode
            await self._run_single_episode()

            # Small delay between episodes
            await asyncio.sleep(0.5)

    async def _run_single_episode(self):
        """Run a single inference episode with step-by-step updates."""
        async with self._episode_lock:
            await self._serve_episode()

    async def _serve_episode(self) -> None:
        try:
            await self._broadcast_to_clients(self._begin_served_episode())
            while self._served is not None:
                for message in self._advance_served_episode():
                    await self._broadcast_to_clients(message)
                # Delay for human viewing
                if self._served is not None and self.is_running:
                    await asyncio.sleep(self.step_delay)
        finally:
            self._abandon_served_episode()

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

    def _begin_served_episode(self) -> dict[str, Any]:
        """Reset the viewer population once for a new episode and return its ``episode_start`` message."""
        if self.compiled_universe is None or self.env is None or self.population is None or self.curriculum is None:
            raise RuntimeError("Live inference requires initialized serving components")
        if self._served is not None:
            raise RuntimeError("A served episode is already open")
        env, population = self.env, self.population
        policy_mode, max_steps = self.evaluation_view.policy_mode, self.evaluation_view.episode_cap
        self.current_episode += 1
        self.current_step = 0

        # Reset affordance interaction tracking
        self.affordance_interactions = {name: 0 for name in env.affordance_slots}

        self._require_serving_curiosity()
        population.current_obs = env.begin_viewer_episode()
        for index in range(population.num_agents):
            population._reset_hidden_state(index)
            population.runtime_registry.set_epsilon(agent_idx=index, epsilon=self.evaluation_view.epsilon)

        # Sync curriculum metrics to runtime registry
        population._sync_curriculum_metrics()
        episode_telemetry = self._build_agent_telemetry()
        agent_snapshot = (
            episode_telemetry["agents"][0]
            if episode_telemetry["agents"]
            else {
                "curriculum_stage": 1,
                "epsilon": self.evaluation_view.epsilon,
            }
        )
        current_stage = int(agent_snapshot["curriculum_stage"])
        epsilon_snapshot = self.evaluation_view.epsilon
        self._served = _ServedEpisode(policy_mode, max_steps, agent_snapshot, [])

        # Episode start with curriculum info and substrate metadata
        return {
            "type": "episode_start",
            "schema_version": LIVE_INFERENCE_SCHEMA_VERSION,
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
            "curriculum_stage": current_stage,
            "telemetry": episode_telemetry,
            "substrate": self._build_substrate_metadata(),
        }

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

    def _advance_served_episode(self) -> list[dict[str, Any]]:
        """Take one decision in the open episode; return world 0's display update and, at its end, ``episode_end``."""
        actions, q_values, rewards, dones, info = self._served_decision()
        served, env = self._served, self.env
        assert served is not None and env is not None

        # Track successful interactions (only count if interaction actually succeeded)
        successful_interactions = info.get("successful_interactions", {})
        if 0 in successful_interactions:
            affordance_name = successful_interactions[0]
            self.affordance_interactions[affordance_name] += 1

        done = bool(dones[0].item())
        metric = self.evaluation_view.reward_metric
        delivered = float(rewards[0].item())
        components = {name: float(info["reward_components"][name][0].item()) for name in _REWARD_COMPONENTS}
        score = delivered if metric == "total" else components[metric]
        served.reward_rows.append(
            (delivered, components["extrinsic"], components["intrinsic"], components["shaping"], components["adjustment"])
        )
        total, extrinsic, intrinsic, shaping, adjustment = accumulate_rows(served.reward_rows)
        totals = {
            "extrinsic": extrinsic,
            "intrinsic": intrinsic,
            "shaping": shaping,
            "adjustment": adjustment,
            "composition": derive_composition(total, extrinsic, intrinsic, shaping, adjustment),
        }
        metric_total = total if metric == "total" else totals[metric]
        self.current_step += 1

        # The viewer still displays the selected metric. Publish the delivered ledger separately.
        terminal_id = env.terminal_for_lane(0)
        reason: CompletionReason | None = None
        if done:
            reason = "authored_terminal"
        elif self.current_step >= served.max_steps:
            reason = "cap"
        update = self._state_update_message(
            metric_total,
            int(actions[0].item()),
            q_values[0],
            score,
            terminal_id=terminal_id,
            completion_reason=reason,
            action_masks=info["entry_action_masks"][0].tolist(),
            entry_hour=info["entry_time_of_day"],
        )
        update.update(
            reward=delivered,
            cumulative_total_reward=total,
            reward_metric=metric,
            events=event_record(info["events"], 0),
            reward_inputs=reward_inputs_for_lane(info, env.level.reward_program, 0),
            successor_action_masks=info["successor_action_masks"][0].tolist(),
            interaction=interaction_record(info["interaction"], 0),
            active_effects=env.effect_records_for_lane(0),
            measurements=None,
            **{f"{name}_reward": value for name, value in components.items()},
        )
        if reason is None:
            return [update]

        # Live display follows lane zero. Other unfinished worlds are cut if it stops early.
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
        measurements = measure_episode(env.level, env, endings)
        if measurements is not None:
            update["measurements"] = measurements.for_lane(0)

        agent_snapshot = served.agent_snapshot
        final_telemetry = self._build_agent_telemetry()
        final_agent_snapshot = final_telemetry["agents"][0] if final_telemetry["agents"] else agent_snapshot
        final_stage = int(final_agent_snapshot["curriculum_stage"])
        final_epsilon = self.evaluation_view.epsilon

        # Prepare affordance stats for episode summary
        affordance_stats = [
            {"name": name, "count": count} for name, count in sorted(self.affordance_interactions.items(), key=lambda x: x[1], reverse=True)
        ]

        # The drawn variables' final values for the episode summary.
        final_meters = self._bar_values(env)

        # Get agent age and progress toward the viewer's episode cap for episode summary
        agent_age = int(env.step_counts[0].item())
        lifetime_progress = float(agent_age / served.max_steps)

        end = {
            "type": "episode_end",
            "schema_version": LIVE_INFERENCE_SCHEMA_VERSION,
            "evaluation_identity": self.evaluation_view.evaluation_identity,
            "checkpoint_sequence": self.checkpoint_sequence,
            "episode": self.current_episode,
            "steps": self.current_step,
            "total_reward": total,
            "reward_metric": metric,
            "reward_metric_total": metric_total,
            **{f"{name}_reward": value for name, value in totals.items()},
            "reason": reason,
            "terminal_id": terminal_id,
            "measurements": update["measurements"],
            "events": list(env.events_for_lane(0, steps=self.current_step)),
            "checkpoint": self.current_checkpoint_path.stem if self.current_checkpoint_path else "None",
            "checkpoint_episode": self.current_checkpoint_episode,
            "total_episodes": self.total_episodes,
            "epsilon": final_epsilon,
            "curriculum_stage": final_stage,
            "telemetry": final_telemetry,
            "affordance_stats": affordance_stats,  # Include affordance usage for episode summary
            "final_meters": final_meters,  # Final meter states
            "agent_age": agent_age,  # Live transitions
            "lifetime_progress": lifetime_progress,  # 0.0-1.0 progress toward the episode cap
        }
        self._abandon_served_episode()
        logger.info(f"Episode {self.current_episode} complete: {self.current_step} steps, reward: {total:.2f}")
        return [update, end]

    def _state_update_message(
        self,
        cumulative_reward: float,
        last_action: int,
        q_values: torch.Tensor,
        step_reward: float,
        *,
        terminal_id: str | None,
        completion_reason: CompletionReason | None,
        action_masks: list[bool],
        entry_hour: int | None,
    ) -> dict[str, Any]:
        """Build the display state for the decision just taken from its recorded Q-values."""
        # Ensure environment and population are initialized
        assert self.env is not None, "Environment must be initialized before broadcasting state"
        assert self.population is not None, "Population must be initialized before broadcasting state"

        # Get agent position (substrate-agnostic)
        # agent_pos is a list of length substrate.position_dim
        # - 2D: [x, y]
        # - 3D: [x, y, z]
        # - Aspatial: []
        agent_pos = self.env.positions[0].cpu().tolist()

        # Use the predecessor mask already verified for this decision.
        expected_actions = self.env.action_dim
        if len(action_masks) != expected_actions:
            raise ValueError(
                f"Action mask length ({len(action_masks)}) does not match action_dim ({expected_actions}); "
                "config must explicitly enumerate all actions."
            )

        meters = self._bar_values(self.env)

        # Convert Q-values to list for JSON serialization (enforce full action space)
        q_values_list = q_values.cpu().tolist()

        # Prepare affordance interaction counts (sorted by count descending)
        affordance_stats = [
            {"name": name, "count": count} for name, count in sorted(self.affordance_interactions.items(), key=lambda x: x[1], reverse=True)
        ]

        agent_age = int(self.env.step_counts[0].item())
        return {
            **self._frame_state(
                substrate=self.env.substrate.describe(),
                position=agent_pos,
                affordance_layout=self.env.affordance_map_for_world(lane=0),
                last_action=last_action,
                meters=meters,
                q_values=q_values_list,
                action_masks=action_masks,
                step=self.current_step,
                step_reward=step_reward,
                cumulative_reward=cumulative_reward,
                epsilon=self.evaluation_view.epsilon,
                affordance_stats=affordance_stats,
                time_of_day=entry_hour,
                interaction_progress=(
                    self.env.interaction_progress_fraction(lane=0)
                    if self.env.vtc_interaction_progress_program.has_multi_tick_affordances()
                    else None
                ),
                agent_age=agent_age,
                lifetime_progress=agent_age / self.evaluation_view.episode_cap,
                terminal_id=terminal_id,
                completion_reason=completion_reason,
            ),
            "checkpoint_sequence": self.checkpoint_sequence,
            "checkpoint_episode": self.current_checkpoint_episode,
            "total_episodes": self.total_episodes,
            "_debug_total_episodes": self.total_episodes,
            "telemetry": self._build_agent_telemetry(),
        }

    def _frame_state(
        self,
        *,
        substrate: SubstrateDescription,
        position: list[int | float],
        affordance_layout: Mapping[str, list[int | float]],
        last_action: int,
        meters: dict[str, float],
        q_values: list[float],
        action_masks: list[bool],
        step: int,
        step_reward: float,
        cumulative_reward: float,
        epsilon: float,
        affordance_stats: list[dict[str, Any]],
        time_of_day: int | None,
        interaction_progress: float | None,
        agent_age: int,
        lifetime_progress: float | None,
        terminal_id: str | None,
        completion_reason: CompletionReason | None,
    ) -> dict[str, Any]:
        """Publish one viewer frame shape, independent of where the sample came from."""
        axes = {2: ("x", "y"), 3: ("x", "y", "z")}.get(substrate["rank"], ())
        affordances = [
            {"type": name, "icon": self._affordance_icon(name), **dict(zip(axes, coordinates[: len(axes)], strict=True))}
            for name, coordinates in affordance_layout.items()
        ]
        agent_color = "blue" if self.mode == "replay" else "#4CAF50"
        grid = self._build_grid_data(substrate, position, last_action, affordances, agent_color=agent_color)
        frame = {
            "type": "state_update",
            "mode": self.mode,
            "schema_version": LIVE_INFERENCE_SCHEMA_VERSION,
            "step": step,
            "terminal_id": terminal_id,
            "completion_reason": completion_reason,
            "cumulative_reward": cumulative_reward,
            "step_reward": step_reward,
            "epsilon": epsilon,
            "substrate": substrate,
            "grid": grid,
            "last_action": last_action,
            "agent_meters": {"agent_0": {"meters": meters}},
            "q_values": q_values,
            "action_masks": action_masks,
            "affordance_stats": affordance_stats,
            "temporal": {
                "time_of_day": time_of_day,
                "interaction_progress": interaction_progress,
                "agent_age": agent_age,
                "lifetime_progress": lifetime_progress,
            },
        }
        if grid is None:
            frame["affordances"] = affordances
        return frame

    @staticmethod
    def _build_grid_data(
        substrate: SubstrateDescription | None, agent_pos: list, last_action: int, affordances: list, *, agent_color: str
    ) -> dict | None:
        """Project the renderable geometry into a frame for the 2-D viewer."""
        if substrate is None or substrate["kind"] != "grid" or substrate["rank"] != 2:
            return None
        width, height = substrate["sizes"]
        return {
            "width": width,
            "height": height,
            "blocked": substrate["blocked"],
            "agents": [{"id": "agent_0", "x": agent_pos[0], "y": agent_pos[1], "color": agent_color, "last_action": last_action}],
            "affordances": affordances,
        }

    async def _broadcast_to_clients(self, message: dict):
        """Broadcast message to all connected clients."""
        dead_clients = set()
        # Iterate over a copy to avoid "Set changed size during iteration" error
        for client in list(self.clients):
            try:
                await client.send_json(message)
            except Exception as e:
                logger.warning(f"Failed to send to client: {e}")
                dead_clients.add(client)

        # Remove dead clients
        self.clients -= dead_clients

    def _require_replay_source(self, command: str) -> tuple[Path, Path]:
        """The run's metrics database and the base its recording locators are relative to.

        The source database's run sink binding names the run's admitted recording roots. Every
        root is a locator under the run's checkpoint namespace, and every recording index row's
        ``file_path`` is relative to that namespace, so one base serves all of the run's roots.
        Read per request: a run still training may bind its first root after the viewer starts.
        """
        if self.source_db_path is None:
            raise WebSocketCommandError(
                command,
                "Replay is not available: this viewer was launched without the run's metrics database "
                "(--source-db), which records where the run's recordings live.",
            )
        try:
            roots = read_recording_roots(self.source_db_path)
        except (OSError, ValueError) as error:
            raise WebSocketCommandError(command, f"Replay is not available: {error}") from None
        if not roots:
            raise WebSocketCommandError(
                command,
                f"Replay is not available: run {self.source_run_id!r} has no recording root in {self.source_db_path}; "
                "it was trained without run.envelope.recording.",
            )
        return self.source_db_path, run_directory(self.checkpoint_dir.absolute(), self.source_run_id)

    def _replay_lane(self, source: tuple[Path, Path], lane: int) -> ReplayManager:
        """A replay reader for one recorded lane of the served run."""
        database, recordings = source
        return ReplayManager(database, recordings, run_id=self.source_run_id, lane=lane)

    def _recorded_lanes(self, source: tuple[Path, Path]) -> list[int]:
        """The lanes the served run recorded, from its recording index."""
        return sorted({row["lane"] for row in read_scoped_recordings(source[0], run_id=self.source_run_id, lane=None)})

    async def _handle_load_replay(self, websocket: WebSocket, data: dict):
        """Load one recording, selected by run, lane and episode, and enter replay mode."""
        command = "load_replay"
        run_id = data.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise WebSocketCommandError(command, f"load_replay requires the recording's 'run_id' string, got {_json_kind(run_id)}.")
        lane = _index_argument(command, data, "lane")
        episode_id = _index_argument(command, data, "episode_id")
        if run_id != self.source_run_id:
            raise WebSocketCommandError(
                command, f"This viewer serves run {self.source_run_id!r}; it cannot replay a recording of run {run_id!r}."
            )
        source = self._require_replay_source(command)
        replay = self._replay_lane(source, lane)

        # Keep the installed view and playback running until validation succeeds.
        try:
            candidate = replay.read_episode(episode_id)
        except UnsupportedRecordingFormatError as exc:
            raise WebSocketCommandError(command, str(exc)) from None
        if candidate is None:
            try:
                lanes: list[int] | None = self._recorded_lanes(source)
            except OSError, ValueError:
                lanes = None  # The reader's own refusal has been logged.
            if lanes is not None and lane not in lanes:
                raise WebSocketCommandError(
                    command,
                    f"Run {run_id!r} recorded no episodes on lane {lane}; it recorded lanes {lanes}. "
                    "A run records only the world declared by run.envelope.recording.lane.",
                )
            raise WebSocketCommandError(command, f"Failed to load episode {episode_id} of lane {lane}")
        recorded = candidate["metadata"]["substrate"]
        served = self._build_substrate_metadata()
        if recorded != served:
            raise WebSocketCommandError(command, f"Episode {episode_id} arena {recorded} does not match the served arena {served}.")

        # A paused live episode runs on to its end: let it finish before the first replay frame,
        # so no live frame follows the replay onto the clients.
        self.is_running = False
        async with self._episode_lock:
            replay.install(episode_id, candidate)
            self.replay_manager = replay
            self.replay_playing = False
            self.mode = "replay"
            metadata = candidate["metadata"]
            await self._broadcast_to_clients(
                {
                    "type": "replay_loaded",
                    "schema_version": LIVE_INFERENCE_SCHEMA_VERSION,
                    "run_id": run_id,
                    "lane": lane,
                    "episode_id": episode_id,
                    "metadata": {
                        "live_transitions": metadata["live_transitions"],
                        "total_reward": metadata["total_reward"],
                        "extrinsic_reward": metadata["extrinsic_reward"],
                        "intrinsic_reward": metadata["intrinsic_reward"],
                        "shaping_reward": metadata["shaping_reward"],
                        "adjustment_reward": metadata["adjustment_reward"],
                        "composition_reward": metadata["composition_reward"],
                        "completion_reason": metadata["completion_reason"],
                        "terminal_id": metadata["terminal_id"],
                        "measurements": metadata["measurements"],
                        "curriculum_stage": metadata["curriculum_stage"],
                        "timestamp": metadata["timestamp"],
                    },
                    "total_steps": replay.get_total_steps(),
                }
            )
            # Send first step
            await self._send_replay_step()
        logger.info("Loaded replay: run %r, lane %d, episode %d", run_id, lane, episode_id)

    async def _handle_list_recordings(self, websocket: WebSocket, data: dict):
        """List the served run's recordings on every lane it recorded, newest episode first."""
        command = "list_recordings"
        filters = _recording_filters(data)
        source = self._require_replay_source(command)
        try:
            lanes = self._recorded_lanes(source)
            recordings = [row for lane in lanes for row in self._replay_lane(source, lane).list_recordings(**filters)]
        except UnsupportedRecordingFormatError as exc:
            raise WebSocketCommandError(command, str(exc)) from None
        except (OSError, ValueError) as exc:
            logger.warning("Could not list selected recordings: %s", exc)
            raise WebSocketCommandError(command, "Selected recording history could not be verified") from None
        recordings.sort(key=lambda row: (-row["episode_id"], row["lane"]))
        await websocket.send_json(
            {"type": "recordings_list", "schema_version": LIVE_INFERENCE_SCHEMA_VERSION, "recordings": recordings[: filters["limit"]]}
        )

    async def _handle_replay_control(self, websocket: WebSocket, data: dict):
        """Handle replay_control command."""
        command = "replay_control"
        action = data.get("action")
        if action not in ("play", "pause", "step", "seek"):
            raise WebSocketCommandError(
                command, f"replay_control 'action' must be one of play, pause, step or seek, got {json.dumps(action)}."
            )
        if action == "seek":
            seek_step = _index_argument(command, data, "seek_step")
        if self.replay_manager is None or not self.replay_manager.is_loaded():
            raise WebSocketCommandError(command, "No replay loaded")

        if action == "play":
            self._start_replay()
        elif action == "pause":
            self.replay_playing = False
        elif action == "step":
            await self._replay_single_step()
        else:
            if not self.replay_manager.seek(seek_step):
                total = self.replay_manager.get_total_steps()
                raise WebSocketCommandError(command, f"Invalid seek step {seek_step}: the replay has steps 0..{total - 1}.")
            await self._send_replay_step()

    async def _run_replay_loop(self):
        """Advance the loaded replay one recorded frame per step delay; the frame on screen is the current one."""
        logger.info("Replay loop started")

        while self.replay_playing and self.replay_manager is not None and self.replay_manager.next_step() is not None:
            await self._send_replay_step()
            await asyncio.sleep(self.step_delay)

        # End of replay (an unloaded replay has no end to announce)
        if self.replay_manager is not None and self.replay_manager.is_loaded() and self.replay_manager.is_at_end():
            await self._announce_replay_finished()

    async def _replay_single_step(self):
        """Advance the loaded replay one frame and show it; stepping past the last frame finishes the replay."""
        if self.replay_manager is None or not self.replay_manager.is_loaded():
            return
        if self.replay_manager.next_step() is not None:
            await self._send_replay_step()
        else:
            await self._announce_replay_finished()

    async def _announce_replay_finished(self) -> None:
        assert self.replay_manager is not None
        self.replay_playing = False
        await self._broadcast_to_clients({"type": "replay_finished", "episode_id": self.replay_manager.episode_id})
        logger.info("Replay finished")

    async def _send_replay_step(self):
        """Send current replay step to all clients."""
        if not self.replay_manager or not self.replay_manager.is_loaded():
            return

        step_data = self.replay_manager.get_current_step()
        if step_data is None:
            return

        metadata = self.replay_manager.get_metadata()
        affordances = self.replay_manager.get_affordances()

        assert metadata is not None
        cumulative_reward = self.replay_manager.get_current_cumulative_reward()
        epsilon = step_data["epsilon"]
        state_update = {
            **self._frame_state(
                substrate=metadata["substrate"],
                position=step_data["position"],
                affordance_layout=affordances,
                last_action=step_data["action"],
                meters=dict(zip(metadata["state_names"], step_data["state"], strict=True)),
                q_values=step_data["q_values"] or [],
                action_masks=step_data["action_masks"],
                step=step_data["step"],
                step_reward=step_data["reward"],
                cumulative_reward=cumulative_reward,
                epsilon=metadata["epsilon"] if epsilon is None else epsilon,
                affordance_stats=[],
                time_of_day=step_data["time_of_day"],
                interaction_progress=step_data["interaction_progress"],
                agent_age=step_data["step"] + 1,
                lifetime_progress=None,  # The recording stores the actual duration.
                terminal_id=metadata["terminal_id"] if step_data["done"] else None,
                completion_reason=metadata["completion_reason"] if step_data["step"] + 1 == metadata["live_transitions"] else None,
            ),
            "episode_id": metadata["episode_id"],
            "events": step_data["events"],
            "interaction": step_data["interaction"],
            "active_effects": step_data["active_effects"],
            "successor_action_masks": step_data["successor_action_masks"],
            "reward_inputs": step_data["reward_inputs"],
            "measurements": metadata["measurements"] if step_data["step"] + 1 == metadata["live_transitions"] else None,
            "reward": step_data["reward"],
            "reward_metric": "total",
            "cumulative_total_reward": cumulative_reward,
            **{f"{name}_reward": step_data[f"{name}_reward"] for name in _REWARD_COMPONENTS},
            "replay_metadata": {
                "total_steps": self.replay_manager.get_total_steps(),
                "current_step": self.replay_manager.get_current_step_index(),
                "events": (
                    [row["events"] for row in self.replay_manager.steps if row["events"]["matched"]]
                    if step_data["step"] + 1 == metadata["live_transitions"]
                    else None
                ),
                "live_transitions": metadata["live_transitions"],
                "total_reward": metadata["total_reward"],
                "extrinsic_reward": metadata["extrinsic_reward"],
                "intrinsic_reward": metadata["intrinsic_reward"],
                "shaping_reward": metadata["shaping_reward"],
                "adjustment_reward": metadata["adjustment_reward"],
                "composition_reward": metadata["composition_reward"],
                "completion_reason": metadata["completion_reason"],
                "terminal_id": metadata["terminal_id"],
                "measurements": metadata["measurements"],
                "curriculum_stage": metadata["curriculum_stage"],
            },
        }

        await self._broadcast_to_clients(state_update)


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
    )
    if run_seed is not None:
        server.select_run_seed(run_seed)

    logger.info("Starting live inference server on %s:%s", host, port)
    logger.info("Allowed origins: %s", ", ".join(server.allowed_origins))
    logger.info(f"Checkpoint directory: {checkpoint_dir}")
    logger.info(f"Step delay: {step_delay}s ({1 / step_delay:.1f} steps/sec)")
    if config_dir:
        logger.info(f"Config directory: {config_dir}")
    logger.info(f"Connect Vue frontend to: ws://localhost:{port}/ws")

    uvicorn.run(server.app, host=host, port=port)


def main(argv: Sequence[str] | None) -> None:
    """Command-line entry point: ``python -m townlet.demo.live_inference``."""
    import argparse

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
    parser.add_argument("--step-delay", type=float, default=0.2)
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
    )


if __name__ == "__main__":
    main(None)
