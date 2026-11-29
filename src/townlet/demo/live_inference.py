"""Live inference server for multi-day demo.

Runs inference on the latest checkpoint while training happens in background.
Provides step-by-step visualization at human-watchable speed.
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from townlet.config.exploration_policy import ExplorationRuntime, build_exploration
from townlet.config.world_roster import WorldRosterDeclaration, canonical_bytes, validate_world_snapshot
from townlet.curriculum.base import CurriculumManager
from townlet.curriculum.factory import build_curriculum
from townlet.demo.database import DemoDatabase
from townlet.demo.presentation import build_meter_metadata, presentation_payload
from townlet.environment.vectorized_env import WorldReceiptIssuer
from townlet.environment.viewer_world import ViewerWorld
from townlet.exploration.scoped_curiosity import CuriosityBank
from townlet.exploration.world_curiosity_state import WorldCuriosityDescriptor
from townlet.population.vectorized import VectorizedPopulation
from townlet.recording.replay import ReplayManager
from townlet.substrate.continuous import ContinuousSubstrate
from townlet.substrate.grid2d import Grid2DSubstrate
from townlet.substrate.grid3d import Grid3DSubstrate
from townlet.substrate.gridnd import GridNDSubstrate
from townlet.training.checkpoint_utils import (
    assert_checkpoint_identity,
    latest_demo_checkpoint,
    load_verified_demo_checkpoint,
    validate_demo_checkpoint_payload,
    validate_demo_checkpoint_runtime_fields,
    validate_demo_continuation_fields,
    validate_demo_world_boundary,
)
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

logger = logging.getLogger(__name__)


TELEMETRY_SCHEMA_VERSION = "1.0.0"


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

    snapshot = population.build_telemetry_snapshot(episode_index=episode_index)
    snapshot["schema_version"] = TELEMETRY_SCHEMA_VERSION
    return snapshot


class LiveInferenceServer:
    """Runs inference on latest checkpoint with step-by-step WebSocket streaming."""

    def __init__(
        self,
        checkpoint_dir: Path | str,
        level_name: str | None = None,
        port: int = 8766,
        step_delay: float = 0.2,
        total_episodes: int = 5000,  # Expected total episodes in training run
        config_dir: Path | str | None = None,  # Config pack directory
        db_path: Path | str | None = None,  # Optional database path for replay
        recordings_dir: Path | str | None = None,  # Optional recordings directory for replay
        *,
        world_roster: WorldRosterDeclaration,
    ):
        """Initialize live inference server.

        Args:
            checkpoint_dir: Directory containing training checkpoints
            level_name: Which curriculum level to run. Required.
            world_roster: Authored identities for the selected run.
            port: WebSocket port
            step_delay: Delay between steps in seconds (0.2 = 5 steps/sec)
            total_episodes: Expected total episodes for training run (for progress gauge)
            config_dir: Optional config pack directory
            db_path: Optional database path for replay mode
            recordings_dir: Optional recordings directory for replay mode
        """
        if not isinstance(world_roster, WorldRosterDeclaration):
            raise ValueError("live inference requires an explicit world roster")
        self.world_roster = world_roster
        self.checkpoint_dir = Path(checkpoint_dir)
        if level_name is None:
            raise ValueError("level_name is required for live inference; implicit default level selection is not supported.")
        self.level_name = level_name
        self.port = port
        self.step_delay = step_delay
        self.total_episodes = total_episodes
        logger.info(f"LiveInferenceServer initialized with total_episodes={total_episodes}")
        if config_dir is None:
            raise ValueError("LiveInferenceServer requires config_dir to compile the universe.")
        self.config_dir = Path(config_dir)
        self.compiler = UniverseCompiler()
        self.compiled_universe: CompiledUniverse | None = None

        if torch.cuda.is_available():
            self.device = torch.device("cuda", torch.cuda.current_device())
        else:
            self.device = torch.device("cpu")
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

        # Episode state (live inference mode)
        self.is_running = False
        self._episode_lock = asyncio.Lock()
        self.current_episode = 0
        self.current_step = 0

        # Affordance interaction tracking (for UI display)
        self.affordance_interactions: dict[str, int] = {}  # {affordance_name: count}

        # Checkpoint auto-update mode
        self.auto_checkpoint_mode = False  # If true, automatically check for new checkpoints after each episode

        # Replay mode
        self.mode: str = "inference"  # "inference" or "replay"
        self.replay_manager: ReplayManager | None = None
        self.replay_playing: bool = False

        if (db_path is None) != (recordings_dir is None):
            raise ValueError("Replay mode requires both db_path and recordings_dir, or neither.")
        if db_path is not None and recordings_dir is not None:
            database = DemoDatabase(Path(db_path))
            self.replay_manager = ReplayManager(database, Path(recordings_dir))
            logger.info(f"Replay mode initialized: db={db_path}, recordings={recordings_dir}")

        # Q-value logging (auto-closed via shutdown / destructor)
        self._qvalue_log_path = Path("qvalues_inference.log")
        self._qvalue_log_file = self._open_qvalue_log()

        @asynccontextmanager
        async def lifespan(_: FastAPI) -> AsyncIterator[None]:
            await self.startup()
            try:
                yield
            finally:
                await self.shutdown()

        # FastAPI app
        self.app = FastAPI(title="Hamlet Live Inference Server", lifespan=lifespan)

        # Enable CORS for frontend
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        # Register routes
        self.app.websocket("/ws")(self.websocket_endpoint)
        self.app.websocket("/ws/training")(self.websocket_endpoint)  # Same endpoint, different name

    def _build_agent_telemetry(self) -> dict[str, Any]:
        """Return telemetry payload for current agent registry."""
        if not self.population:
            return {"schema_version": TELEMETRY_SCHEMA_VERSION, "episode_index": None, "agents": []}
        return build_agent_telemetry_payload(self.population, episode_index=self.current_episode)

    def _build_observer_metadata(self) -> dict[str, Any]:
        """What a frontend needs to render the universe without knowing what the game is.

        ``meters``: declared bounds, lethality and cascade edges per meter, in compiled order.
        ``presentation``: the pack's opt-in ``presentation`` declaration as JSON, read from the
        compiled artifact, or ``None`` — the honest default (PDR-0025). Both are static per
        universe and ride on ``connected``.
        """
        if self.compiled_universe is None:
            return {"meters": [], "presentation": None}
        return {
            "meters": build_meter_metadata(self.compiled_universe),
            "presentation": presentation_payload(self.compiled_universe.presentation),
        }

    def _affordance_icon(self, name: str) -> str | None:
        """The declared icon for an affordance, or ``None`` when the pack declares none."""
        if self.compiled_universe is None or self.compiled_universe.presentation is None:
            return None
        entry = self.compiled_universe.presentation.affordances.get(name)
        return entry.icon if entry is not None else None

    def _build_substrate_metadata(self) -> dict[str, Any]:
        """Build substrate metadata for WebSocket messages.

        Returns:
            Dict with substrate type, dimensions, and topology (if applicable).
            Used by frontend to dispatch correct renderer.

        Example:
            Grid2D: {"type": "grid2d", "position_dim": 2, "topology": "square", "width": 8, "height": 8, ...}
            GridND: {"type": "gridnd", "position_dim": 7, "topology": "hypercube", "dimension_sizes": [5,5,5,5,5,5,5], ...}
            Continuous2D: {"type": "continuous2d", "position_dim": 2, "bounds": [...], ...}
            Aspatial: {"type": "aspatial", "position_dim": 0}
        """
        if not self.env:
            return {"type": "unknown", "position_dim": 0}

        substrate = self.env.substrate

        # Derive substrate type from class name (Grid2DSubstrate -> "grid2d")
        substrate_type = type(substrate).__name__.lower().replace("substrate", "")

        metadata = {
            "type": substrate_type,
            "position_dim": substrate.position_dim,
        }

        # Add topology if substrate has it (grid substrates only)
        if hasattr(substrate, "topology"):
            metadata["topology"] = substrate.topology

        # Add type-specific metadata with type narrowing
        if isinstance(substrate, Grid2DSubstrate):
            metadata["width"] = substrate.width
            metadata["height"] = substrate.height
            metadata["boundary"] = substrate.boundary
            metadata["distance_metric"] = substrate.distance_metric

        elif isinstance(substrate, Grid3DSubstrate):
            metadata["width"] = substrate.width
            metadata["height"] = substrate.height
            metadata["depth"] = substrate.depth
            metadata["boundary"] = substrate.boundary
            metadata["distance_metric"] = substrate.distance_metric

        elif isinstance(substrate, GridNDSubstrate):
            metadata["dimension_sizes"] = substrate.dimension_sizes
            metadata["boundary"] = substrate.boundary
            metadata["distance_metric"] = substrate.distance_metric

        elif isinstance(substrate, ContinuousSubstrate):
            # Continuous substrates (1D/2D/3D/ND)
            metadata["bounds"] = substrate.bounds
            metadata["boundary"] = substrate.boundary
            metadata["movement_delta"] = substrate.movement_delta
            metadata["interaction_radius"] = substrate.interaction_radius
            metadata["distance_metric"] = substrate.distance_metric

        # Aspatial has no additional metadata

        return metadata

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
        self._close_qvalue_log()

    def __del__(self):
        """Best-effort cleanup when GC collects the server."""
        try:
            self._close_qvalue_log()
        except Exception:
            # Destructors must never raise; loggers may already be torn down
            pass

    def _open_qvalue_log(self):
        """Open Q-value log file with line buffering."""
        try:
            return self._qvalue_log_path.open("w", buffering=1)
        except OSError as exc:
            logger.warning(f"Unable to open Q-value log at {self._qvalue_log_path}: {exc}")
            return None

    def _close_qvalue_log(self):
        """Close Q-value log if open."""
        if self._qvalue_log_file:
            try:
                self._qvalue_log_file.close()
            finally:
                self._qvalue_log_file = None

    def _initialize_components(self):
        """Initialize environment and agent components."""
        logger.info("Compiling universe for live inference from %s", self.config_dir)
        self.compiled_universe = self.compiler.compile(self.config_dir, primary_level=self.level_name)

        level_meta = self.compiled_universe.get_level(self.level_name)

        effective = self.compiled_universe.effective_run
        training = effective.training
        loop = training.training_loop
        num_agents = training.population.size
        world_ids = self.world_roster.world_ids
        self.env = ViewerWorld.from_universe(
            self.compiled_universe,
            level_name=self.level_name,
            num_agents=num_agents,
            device=self.device,
            world_roster=self.world_roster,
            training_seed=training.seed,
            lane_world_ids=world_ids,
        )
        self.curriculum = build_curriculum(
            training,
            curriculum_options=effective.options.curriculum,
            static_policy=effective.static_policy,
            device=self.device,
        )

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
            policy=effective.exploration,
            descriptor=WorldCuriosityDescriptor.from_policy(
                effective.exploration,
                world_ids=world_ids,
                observation_dim=obs_dim,
                action_dim=self.env.action_dim,
                training_seed=training.seed,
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
            train_frequency=loop.train_frequency,
            batch_size=training.replay_buffer.batch_size,
            sequence_length=loop.sequence_length,
            max_grad_norm=loop.max_grad_norm,
            brain_config=effective.effective_brain,
            max_episodes=loop.max_episodes,
            max_steps_per_episode=loop.max_steps_per_episode,
        )
        serving = effective.options.serving
        if serving is None or serving.policy_mode is None:
            raise ValueError("Live inference requires a resolved serving policy mode")
        self.population.q_network.train(serving.policy_mode == "mc_dropout")
        self.curriculum.initialize_population(num_agents)

    async def _check_and_load_checkpoint(self) -> bool:
        """Check for new checkpoints and load if available.

        Returns:
            True if a new checkpoint was loaded
        """
        async with self._episode_lock:
            return await self._load_latest_checkpoint()

    async def _load_latest_checkpoint(self) -> bool:
        # Find all checkpoints
        latest = latest_demo_checkpoint(self.checkpoint_dir)
        if latest is None:
            logger.warning(f"No checkpoints found in {self.checkpoint_dir}")
            return False

        # Get latest checkpoint
        episode_num, latest_checkpoint = latest

        # Check if it's newer than current
        if latest_checkpoint == self.current_checkpoint_path:
            return False

        # Load checkpoint
        logger.info(f"Loading checkpoint: {latest_checkpoint.name} (episode {episode_num})")

        checkpoint = load_verified_demo_checkpoint(latest_checkpoint)

        # WS-1 task 5 (hamlet-1029f99f4b): the serving path ran ZERO identity guards —
        # digest verification above is INTEGRITY (file not corrupted), not IDENTITY
        # (checkpoint matches this universe). This is the tech-demo path; without the
        # gate it renders an agent trained against a different universe with no error.
        # Raising HERE means no weights are applied below, so the server keeps serving
        # its previous valid checkpoint. No `if ... is not None:` softening — that is
        # the silent skip this unit exists to delete (plan §3 H8).
        if self.compiled_universe is None:
            raise RuntimeError("compiled_universe is None: _initialize_components() must run before a checkpoint can be validated.")
        if self.population is None:
            raise RuntimeError("population is None: _initialize_components() must run before a checkpoint can be validated.")
        if self.env is None:
            raise RuntimeError("env is None: _initialize_components() must run before a checkpoint can be validated.")
        if self.curriculum is None:
            raise RuntimeError("curriculum is None: _initialize_components() must run before a checkpoint can be validated.")

        validate_demo_checkpoint_payload(checkpoint)
        payload_episode = checkpoint["episode"]
        if payload_episode != episode_num:
            raise ValueError(f"Checkpoint filename episode mismatch: filename={episode_num}, payload={payload_episode}.")
        assert_checkpoint_identity(checkpoint, self.compiled_universe, force_new_vfs=False)

        # Validate every outer and nested runtime-bound value before the serving
        # path mutates anything, then apply only the online Q-network as designed.
        validate_demo_checkpoint_runtime_fields(
            checkpoint,
            position_dim=self.env.substrate.position_dim,
            substrate_type=type(self.env.substrate).__name__,
            num_agents=self.population.num_agents,
        )
        validate_demo_world_boundary(checkpoint)
        validate_demo_continuation_fields(checkpoint)
        boundary = checkpoint["native_boundary"]
        world = validate_world_snapshot(
            boundary["world_state"],
            boundary["kind"],
            self.world_roster,
            self.compiled_universe.effective_run.training.seed,
            self.env.semantic_execution_identity,
        )
        population_state = checkpoint["population_state"]
        self.population.validate_observer_checkpoint(population_state, world=world)
        self.curriculum.validate_checkpoint_state(checkpoint["curriculum_state"])
        self.env.install_view(
            kind=boundary["kind"], world=world, layout=checkpoint["affordance_layout"], persistent=checkpoint["vfs_persistent_state"]
        )
        self.population.q_network.load_state_dict(population_state["q_network"])

        epsilon = checkpoint["epsilon"]
        logger.info("Loaded canonical checkpoint epsilon: %.3f", epsilon)

        # Update tracking
        self.current_checkpoint_path = latest_checkpoint
        self.current_checkpoint_episode = episode_num
        self.current_epsilon = epsilon

        # Broadcast model update to all clients
        await self._broadcast_to_clients(
            {
                "type": "model_loaded",
                "model": f"checkpoint_ep{episode_num:05d}",
                "episode": episode_num,
                "total_episodes": self.total_episodes,
                "epsilon": epsilon,
                "message": f"Loaded model from episode {episode_num}",
            }
        )

        return True

    async def websocket_endpoint(self, websocket: WebSocket):
        """WebSocket endpoint for client connections."""
        await websocket.accept()
        self.clients.add(websocket)
        logger.info(f"Client connected. Total clients: {len(self.clients)}")

        # Send connection message with substrate metadata and action labels
        action_labels = self.env.get_action_label_names() if self.env else {}
        await websocket.send_json(
            {
                "type": "connected",
                "message": "Connected to live inference server",
                "available_models": [],
                "mode": "inference",
                "checkpoint": f"checkpoint_ep{self.current_checkpoint_episode:05d}" if self.current_checkpoint_path else "None",
                "checkpoint_episode": self.current_checkpoint_episode,
                "total_episodes": self.total_episodes,
                "epsilon": self.current_epsilon,
                "auto_checkpoint_mode": self.auto_checkpoint_mode,
                "substrate": self._build_substrate_metadata(),
                "action_labels": action_labels,  # Dynamic action space labels
                **self._build_observer_metadata(),
            }
        )

        try:
            # Handle incoming commands
            while True:
                data = await websocket.receive_json()
                await self._handle_command(websocket, data)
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
            raise ValueError("WebSocket payload requires a non-empty string 'command' field.")

        # Replay mode commands
        if command == "load_replay":
            await self._handle_load_replay(websocket, data)

        elif command == "list_recordings":
            await self._handle_list_recordings(websocket, data)

        elif command == "replay_control":
            await self._handle_replay_control(websocket, data)

        # Live inference mode commands
        elif command == "play":
            if self.mode == "replay":
                self.replay_playing = True
                asyncio.create_task(self._run_replay_loop())
                logger.info("Started replay playback")
            else:
                if not self.is_running:
                    self.is_running = True
                    asyncio.create_task(self._run_inference_loop())
                    logger.info("Started inference loop")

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
                asyncio.create_task(self._replay_single_step())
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
            # Manually check for and load new checkpoint
            logger.info("Manual checkpoint refresh requested")
            checkpoint_loaded = await self._check_and_load_checkpoint()
            if checkpoint_loaded:
                logger.info("New checkpoint loaded")
            else:
                logger.info("No new checkpoint available")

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
                raise ValueError("set_speed requires an explicit positive numeric 'speed' field.")
            self.step_delay = 0.2 / speed  # Inverse relationship
            logger.info(f"Speed set to {speed}x (delay: {self.step_delay:.3f}s)")

        else:
            raise ValueError(f"Unknown WebSocket command {command!r}.")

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
        if self.compiled_universe is None or self.env is None or self.population is None or self.curriculum is None:
            raise RuntimeError("Live inference requires initialized serving components")
        options = self.compiled_universe.effective_run.options
        if (
            options.evaluation is None
            or options.evaluation.episode_cap is None
            or options.serving is None
            or options.serving.policy_mode is None
        ):
            raise ValueError("Live inference requires resolved serving and evaluation options")
        max_steps = options.evaluation.episode_cap
        self.current_episode += 1
        self.current_step = 0

        # Reset affordance interaction tracking
        self.affordance_interactions = {name: 0 for name in self.env.affordances.keys()}

        self.population.current_obs = self.env.begin_viewer_episode()
        try:
            await self._stream_active_episode(self.env, self.population, self.curriculum, options.serving.policy_mode, max_steps)
        finally:
            if self.env.world_phase == "viewer-active":
                self.env.end_viewer_episode()

    async def _stream_active_episode(
        self, env: ViewerWorld, population: VectorizedPopulation, curriculum: CurriculumManager, policy_mode: str, max_steps: int
    ) -> None:
        for index in range(population.num_agents):
            population._reset_hidden_state(index)
            population.runtime_registry.set_epsilon(agent_idx=index, epsilon=self.current_epsilon)
        curriculum_decisions = curriculum.get_batch_decisions(None, population.agent_ids)
        current_multiplier = curriculum_decisions[0].depletion_multiplier

        # Sync curriculum metrics to runtime registry
        population.current_curriculum_decisions = curriculum_decisions
        population._sync_curriculum_metrics()
        episode_telemetry = self._build_agent_telemetry()
        agent_snapshot = (
            episode_telemetry["agents"][0]
            if episode_telemetry["agents"]
            else {
                "curriculum_stage": 1,
                "epsilon": self.current_epsilon,
            }
        )
        current_stage = int(agent_snapshot["curriculum_stage"])
        epsilon_snapshot = self.current_epsilon

        # Send episode start with curriculum info and substrate metadata
        await self._broadcast_to_clients(
            {
                "type": "episode_start",
                "policy_mode": policy_mode,
                "episode_cap": max_steps,
                "episode": self.current_episode,
                "checkpoint": f"checkpoint_ep{self.current_checkpoint_episode:05d}",
                "checkpoint_episode": self.current_checkpoint_episode,
                "total_episodes": self.total_episodes,
                "epsilon": epsilon_snapshot,
                "curriculum_stage": current_stage,
                "curriculum_multiplier": float(current_multiplier),
                "telemetry": episode_telemetry,
                "substrate": self._build_substrate_metadata(),
            }
        )

        # Run episode
        done = False
        cumulative_reward = 0.0

        while not done and self.current_step < max_steps:
            # Get action using epsilon-greedy (respects current epsilon from checkpoint)
            actions = population.select_epsilon_greedy_actions(env, self.current_epsilon)

            # Q-values for display: recorded by the selector above. A fallback
            # forward here would advance the rollout hidden state a second time
            # per step (the double-advance WS-1(b) removed) - raise instead.
            q_values = population.last_selected_q_values
            if q_values is None:
                raise RuntimeError(
                    "select_epsilon_greedy_actions recorded no Q-values; refusing a display "
                    "fallback forward (it would double-advance the rollout hidden state)"
                )

            # Step environment with curriculum difficulty
            next_obs, rewards, dones, info = env.step_viewer_episode(actions, current_multiplier)

            # Track successful interactions (only count if interaction actually succeeded)
            successful_interactions = info.get("successful_interactions", {})
            if 0 in successful_interactions:
                affordance_name = successful_interactions[0]
                self.affordance_interactions[affordance_name] += 1

            # Update state
            population.current_obs = next_obs
            done = bool(dones[0].item())
            step_reward = rewards[0].item()  # Capture step reward before accumulating
            cumulative_reward += step_reward
            self.current_step += 1

            # Send state update with Q-values and step reward
            await self._broadcast_state_update(cumulative_reward, int(actions[0].item()), q_values[0], step_reward)

            # Delay for human viewing
            if self.is_running:
                await asyncio.sleep(self.step_delay)

        # Episode complete - use actual cumulative reward earned during episode
        final_cumulative_reward = cumulative_reward
        final_telemetry = self._build_agent_telemetry()
        final_agent_snapshot = final_telemetry["agents"][0] if final_telemetry["agents"] else agent_snapshot
        final_stage = int(final_agent_snapshot["curriculum_stage"])
        final_epsilon = self.current_epsilon

        # Prepare affordance stats for death certificate
        affordance_stats = [
            {"name": name, "count": count} for name, count in sorted(self.affordance_interactions.items(), key=lambda x: x[1], reverse=True)
        ]

        # Get final meter states for death certificate (dynamic from config)
        final_meters = {}
        for meter_name, idx in env.meter_name_to_index.items():
            final_meters[meter_name] = float(env.meters[0, idx].item())

        # Get agent age and lifetime progress for death certificate
        agent_age = int(env.step_counts[0].item())
        lifetime_progress = float(agent_age / env.agent_lifespan)

        await self._broadcast_to_clients(
            {
                "type": "episode_end",
                "episode": self.current_episode,
                "steps": self.current_step,
                "total_reward": final_cumulative_reward,  # Actual cumulative reward earned
                "reason": "done" if done else "max_steps",
                "checkpoint": f"checkpoint_ep{self.current_checkpoint_episode:05d}",
                "checkpoint_episode": self.current_checkpoint_episode,
                "total_episodes": self.total_episodes,
                "epsilon": final_epsilon,
                "curriculum_stage": final_stage,
                "telemetry": final_telemetry,
                "affordance_stats": affordance_stats,  # Include affordance usage for death certificate
                "final_meters": final_meters,  # Meter states at death for death certificate
                "agent_age": agent_age,  # Total steps lived (resets with checkpoint)
                "lifetime_progress": lifetime_progress,  # 0.0-1.0 progress toward retirement
            }
        )

        logger.info(f"Episode {self.current_episode} complete: {self.current_step} steps, reward: {final_cumulative_reward:.2f}")

    async def _broadcast_state_update(self, cumulative_reward: float, last_action: int, q_values: torch.Tensor, step_reward: float = 1.0):
        """Broadcast current state to all clients."""
        # Ensure environment and population are initialized
        assert self.env is not None, "Environment must be initialized before broadcasting state"
        assert self.population is not None, "Population must be initialized before broadcasting state"

        # Get agent position (substrate-agnostic)
        # agent_pos is a list of length substrate.position_dim
        # - 2D: [x, y]
        # - 3D: [x, y, z]
        # - Aspatial: []
        agent_pos = self.env.positions[0].cpu().tolist()

        # Get action masks (which actions are valid)
        action_masks = self.env.get_action_masks()[0].cpu().tolist()
        expected_actions = self.env.action_dim
        if len(action_masks) != expected_actions:
            raise ValueError(
                f"Action mask length ({len(action_masks)}) does not match action_dim ({expected_actions}); "
                "config must explicitly enumerate all actions."
            )

        # Get meters dynamically from environment configuration
        # Use meter_name_to_index to support configs with varying meter sets
        meters = {}
        for meter_name, idx in self.env.meter_name_to_index.items():
            meters[meter_name] = self.env.meters[0, idx].item()

        # Get affordances (substrate-agnostic position handling)
        affordances = []
        for name, pos in self.env.affordances.items():
            pos_list = pos.cpu().tolist()
            affordance_data = {
                "type": name,  # Frontend expects 'type' not 'name'
                "icon": self._affordance_icon(name),
            }

            # Add position data based on substrate dimensionality
            if self.env.substrate.position_dim == 2:
                # 2D grid: use x, y
                affordance_data["x"] = pos_list[0]
                affordance_data["y"] = pos_list[1]
            elif self.env.substrate.position_dim == 3:
                # 3D grid: use x, y, z
                affordance_data["x"] = pos_list[0]
                affordance_data["y"] = pos_list[1]
                affordance_data["z"] = pos_list[2]
            # Aspatial (position_dim=0): no position data needed

            affordances.append(affordance_data)

        # Convert Q-values to list for JSON serialization (enforce full action space)
        q_values_list = q_values.cpu().tolist()

        # Log Q-values and chosen action to file for debugging
        action_names_dict = self.env.get_action_label_names()
        log_line = f"Step {self.current_step}: Action={action_names_dict.get(last_action, 'UNKNOWN')}, Q-values: {q_values_list}\n"
        if self._qvalue_log_file:
            self._qvalue_log_file.write(log_line)
            self._qvalue_log_file.flush()

        # Prepare affordance interaction counts (sorted by count descending)
        affordance_stats = [
            {"name": name, "count": count} for name, count in sorted(self.affordance_interactions.items(), key=lambda x: x[1], reverse=True)
        ]

        # Build state update message
        update = {
            "type": "state_update",
            "step": self.current_step,
            "cumulative_reward": cumulative_reward,
            "step_reward": step_reward,  # Reward for this specific step (0-1 range)
            "epsilon": self.current_epsilon,  # Current exploration rate
            "checkpoint_episode": self.current_checkpoint_episode,  # For training progress bar
            "total_episodes": self.total_episodes,  # For training progress bar
            # DEBUG
            "_debug_total_episodes": self.total_episodes,
            "substrate": self._build_substrate_metadata(),
            "grid": self._build_grid_data(agent_pos, last_action, affordances),
            "agent_meters": {"agent_0": {"meters": meters}},  # MeterPanel expects agent_0.meters nested structure
            "q_values": q_values_list,  # Q-values for all 6 actions
            "action_masks": action_masks,  # Which actions are valid [6] bool list
            "affordance_stats": affordance_stats,  # Interaction counts sorted by frequency
            "telemetry": self._build_agent_telemetry(),
        }

        # Add temporal data (always present, even if temporal mechanics disabled)
        if hasattr(self.env, "time_of_day"):
            # Normalize interaction progress to 0-1 range
            interaction_progress_raw = self.env.interaction_progress[0].item() if hasattr(self.env, "interaction_progress") else 0
            interaction_progress_normalized = 0.0

            if (
                interaction_progress_raw > 0
                and hasattr(self.env, "last_interaction_affordance")
                and self.env.last_interaction_affordance[0] is not None
            ):
                affordance_name = self.env.last_interaction_affordance[0]
                # Get required ticks from affordance engine
                required_ticks = self.env.affordance_engine.get_duration_ticks(affordance_name)
                if required_ticks > 0:
                    interaction_progress_normalized = interaction_progress_raw / required_ticks

            # Get agent age and lifetime progress
            agent_age = int(self.env.step_counts[0].item())
            lifetime_progress = float(agent_age / self.env.agent_lifespan)

            update["temporal"] = {
                "time_of_day": self.env.time_of_day,
                "interaction_progress": interaction_progress_normalized,
                "agent_age": agent_age,  # Total steps lived (resets with checkpoint)
                "lifetime_progress": lifetime_progress,  # 0.0-1.0 progress toward retirement
            }

        await self._broadcast_to_clients(update)

    def _build_grid_data(self, agent_pos: list, last_action: int, affordances: list) -> dict:
        """Build grid data based on substrate type.

        Args:
            agent_pos: Agent position (list of length substrate.position_dim)
            last_action: Last action taken
            affordances: List of affordance dicts with positions

        Returns:
            Grid data dict for frontend rendering
        """
        from townlet.substrate.aspatial import AspatialSubstrate
        from townlet.substrate.grid2d import Grid2DSubstrate

        assert self.env is not None, "Environment must be initialized before building grid data"

        if isinstance(self.env.substrate, Grid2DSubstrate):
            # 2D grid rendering (current implementation)
            return {
                "type": "grid2d",
                "width": self.env.substrate.width,
                "height": self.env.substrate.height,
                "agents": [
                    {
                        "id": "agent_0",
                        "x": agent_pos[0],
                        "y": agent_pos[1],
                        "color": "#4CAF50",
                        "last_action": last_action,
                    }
                ],
                "affordances": affordances,
            }
        elif isinstance(self.env.substrate, AspatialSubstrate):
            # Aspatial rendering (meters-only, no grid)
            return {
                "type": "aspatial",
                # No position data for aspatial substrate
            }
        else:
            # Future: Grid3DSubstrate, GraphSubstrate, etc.
            return {
                "type": "unknown",
                "substrate_type": type(self.env.substrate).__name__,
                "message": "Rendering for this substrate type not yet implemented",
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

    async def _handle_load_replay(self, websocket: WebSocket, data: dict):
        """Handle load_replay command."""
        if not self.replay_manager:
            await websocket.send_json({"type": "error", "message": "Replay not available (no database)"})
            return

        episode_id = data.get("episode_id")
        if episode_id is None:
            await websocket.send_json({"type": "error", "message": "Missing episode_id"})
            return

        # Stop any current playback
        self.is_running = False
        self.replay_playing = False

        # Load episode
        success = self.replay_manager.load_episode(episode_id)
        if not success:
            await websocket.send_json({"type": "error", "message": f"Failed to load episode {episode_id}"})
            return

        # Switch to replay mode
        self.mode = "replay"

        # Send confirmation
        metadata = self.replay_manager.get_metadata()
        if metadata is None:
            await websocket.send_json({"type": "error", "message": "Failed to load episode metadata"})
            return

        await self._broadcast_to_clients(
            {
                "type": "replay_loaded",
                "episode_id": episode_id,
                "metadata": {
                    "survival_steps": metadata["survival_steps"],
                    "total_reward": metadata["total_reward"],
                    "extrinsic_reward": metadata["extrinsic_reward"],
                    "intrinsic_reward": metadata["intrinsic_reward"],
                    "shaping_reward": metadata["shaping_reward"],
                    "completion_reason": metadata["completion_reason"],
                    "curriculum_stage": metadata["curriculum_stage"],
                    "timestamp": metadata["timestamp"],
                },
                "total_steps": self.replay_manager.get_total_steps(),
            }
        )

        # Send first step
        await self._send_replay_step()
        logger.info(f"Loaded replay: episode {episode_id}")

    async def _handle_list_recordings(self, websocket: WebSocket, data: dict):
        """Handle list_recordings command."""
        if not self.replay_manager:
            await websocket.send_json({"type": "error", "message": "Replay not available (no database)"})
            return

        # Extract filters
        filters = data.get("filters", {})
        stage = filters.get("stage")
        reason = filters.get("reason")
        min_reward = filters.get("min_reward")
        max_reward = filters.get("max_reward")
        limit = filters.get("limit", 100)

        # Query recordings
        recordings = self.replay_manager.list_recordings(
            stage=stage,
            reason=reason,
            min_reward=min_reward,
            max_reward=max_reward,
            limit=limit,
        )

        # Send response
        await websocket.send_json(
            {
                "type": "recordings_list",
                "recordings": recordings,
            }
        )

    async def _handle_replay_control(self, websocket: WebSocket, data: dict):
        """Handle replay_control command."""
        if not self.replay_manager or not self.replay_manager.is_loaded():
            await websocket.send_json({"type": "error", "message": "No replay loaded"})
            return

        action = data.get("action")

        if action == "play":
            self.replay_playing = True
            asyncio.create_task(self._run_replay_loop())

        elif action == "pause":
            self.replay_playing = False

        elif action == "step":
            asyncio.create_task(self._replay_single_step())

        elif action == "seek":
            seek_step = data.get("seek_step")
            if seek_step is not None:
                success = self.replay_manager.seek(seek_step)
                if success:
                    await self._send_replay_step()
                else:
                    await websocket.send_json({"type": "error", "message": f"Invalid seek step: {seek_step}"})

    async def _run_replay_loop(self):
        """Main replay loop - streams steps continuously."""
        logger.info("Replay loop started")

        while self.replay_playing and self.replay_manager and not self.replay_manager.is_at_end():
            await self._send_replay_step()
            self.replay_manager.next_step()
            await asyncio.sleep(self.step_delay)

        # End of replay
        if self.replay_manager and self.replay_manager.is_at_end():
            await self._broadcast_to_clients(
                {
                    "type": "replay_finished",
                    "episode_id": self.replay_manager.episode_id,
                }
            )
            self.replay_playing = False
            logger.info("Replay finished")

    async def _replay_single_step(self):
        """Send a single replay step."""
        if not self.replay_manager or not self.replay_manager.is_loaded():
            return

        await self._send_replay_step()
        self.replay_manager.next_step()

    async def _send_replay_step(self):
        """Send current replay step to all clients."""
        if not self.replay_manager or not self.replay_manager.is_loaded():
            return

        step_data = self.replay_manager.get_current_step()
        if step_data is None:
            return

        metadata = self.replay_manager.get_metadata()
        affordances = self.replay_manager.get_affordances()

        # Convert step data to state update format (matching live inference)
        position = step_data["position"]
        meters_tuple = step_data["meters"]
        q_values = step_data.get("q_values")

        # Build grid state
        grid_state = {
            "width": 8,
            "height": 8,
            "agents": [
                {
                    "id": "agent_0",
                    "x": position[0],
                    "y": position[1],
                    "color": "blue",
                    "last_action": step_data["action"],
                }
            ],
            "affordances": [
                {"type": name, "x": pos[0], "y": pos[1], "icon": self._affordance_icon(name)} for name, pos in affordances.items()
            ],
        }

        # Build meter state
        # Get actual meter names from config (supports variable meter counts)
        meter_names = self.env.bars_config.meter_names
        agent_meters = {"agent_0": {"meters": {name: val for name, val in zip(meter_names, meters_tuple)}}}

        # Build state update with substrate metadata
        state_update = {
            "type": "state_update",
            "mode": "replay",
            "episode_id": metadata["episode_id"],
            "step": step_data["step"],
            "reward": step_data["reward"],
            "extrinsic_reward": step_data["extrinsic_reward"],
            "intrinsic_reward": step_data["intrinsic_reward"],
            "shaping_reward": step_data["shaping_reward"],
            "cumulative_reward": self.replay_manager.get_current_cumulative_reward(),
            "substrate": self._build_substrate_metadata(),
            "grid": grid_state,
            "agent_meters": agent_meters,
            "replay_metadata": {
                "total_steps": self.replay_manager.get_total_steps(),
                "current_step": self.replay_manager.get_current_step_index(),
                "survival_steps": metadata["survival_steps"],
                "total_reward": metadata["total_reward"],
                "extrinsic_reward": metadata["extrinsic_reward"],
                "intrinsic_reward": metadata["intrinsic_reward"],
                "shaping_reward": metadata["shaping_reward"],
                "completion_reason": metadata["completion_reason"],
                "curriculum_stage": metadata["curriculum_stage"],
            },
        }

        # Add Q-values if present
        if q_values:
            state_update["q_values"] = q_values

        # Add temporal mechanics if present
        if step_data.get("time_of_day") is not None:
            state_update["time_of_day"] = step_data["time_of_day"]
        if step_data.get("interaction_progress") is not None:
            state_update["interaction_progress"] = step_data["interaction_progress"]

        # Broadcast to all clients
        await self._broadcast_to_clients(state_update)


def run_server(
    checkpoint_dir: str = "checkpoints",
    port: int = 8766,
    step_delay: float = 0.2,
    total_episodes: int = 5000,
    config_dir: str | None = None,
    level_name: str | None = None,
    db_path: str | None = None,
    recordings_dir: str | None = None,
):
    """Run live inference server with optional replay support.

    Args:
        checkpoint_dir: Directory containing training checkpoints
        port: WebSocket port
        step_delay: Delay between steps in seconds
        total_episodes: Expected total training episodes
        config_dir: Config directory (compiled universe source)
        level_name: Explicit curriculum level to run
        db_path: Optional database path for replay mode
        recordings_dir: Optional recordings directory for replay mode
    """
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")

    if config_dir is None:
        raise ValueError("config_dir is required for live inference. Provide the path to the config pack directory.")
    if level_name is None:
        raise ValueError("level_name is required for live inference. Provide the curriculum level to run.")

    roster_bytes = (Path(checkpoint_dir).parent / "run-world-roster.json").read_bytes()
    roster = WorldRosterDeclaration.from_dict(json.loads(roster_bytes))
    if roster_bytes != canonical_bytes(roster.to_dict()) + b"\n":
        raise ValueError("live inference requires the canonical authored run world roster")
    server = LiveInferenceServer(
        checkpoint_dir,
        world_roster=roster,
        level_name=level_name,
        port=port,
        step_delay=step_delay,
        total_episodes=total_episodes,
        config_dir=config_dir,
        db_path=db_path,
        recordings_dir=recordings_dir,
    )

    logger.info(f"Starting live inference server on port {port}")
    logger.info(f"Checkpoint directory: {checkpoint_dir}")
    logger.info(f"Step delay: {step_delay}s ({1 / step_delay:.1f} steps/sec)")
    logger.info(f"Expected total training episodes: {total_episodes}")
    if config_dir:
        logger.info(f"Config directory: {config_dir}")
    logger.info(f"Connect Vue frontend to: ws://localhost:{port}/ws")

    uvicorn.run(server.app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    import sys

    checkpoint_dir = sys.argv[1] if len(sys.argv) > 1 else "checkpoints"
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8766
    step_delay = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2
    total_episodes = int(sys.argv[4]) if len(sys.argv) > 4 else 5000
    config_dir = sys.argv[5] if len(sys.argv) > 5 else None
    level_name = sys.argv[6] if len(sys.argv) > 6 else None

    run_server(checkpoint_dir, port, step_delay, total_episodes, config_dir, level_name)
