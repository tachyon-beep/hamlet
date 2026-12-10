"""
Unified Server Orchestrator

Coordinates training and the live viewer.

Architecture:
- Training runs in background thread
- The viewer is an InferenceSession: a spawned child owns the policy, viewer worlds and
  RNG and serves the public websocket
- Frontend runs as subprocess (npm run dev)

Author: Hamlet Project
Date: November 2, 2025
"""

import logging
import re
import shutil
import stat
import threading
import time
from collections.abc import Sequence
from datetime import datetime
from multiprocessing.process import BaseProcess
from pathlib import Path
from types import MappingProxyType

from townlet.config.resolved_launch import ResolvedLaunch, resolve_launch
from townlet.config.run_config import RunConfig
from townlet.config.world_roster import WorldRosterDeclaration

# Import DemoRunner at module level to avoid atexit threading issues on Python 3.13 and later
# (importing TensorBoard/TensorFlow in background threads triggers atexit registration errors)
from townlet.demo.inference_worker import InferenceSession
from townlet.demo.run_identity import read_training_run, training_event_directory
from townlet.demo.runner import DemoRunner
from townlet.demo.viewer_access import LOOPBACK_HOST
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError, CompilationMessage
from townlet.universe.stages import CompilationStage

logger = logging.getLogger(__name__)


class UnifiedServer:
    """
    Orchestrates training, inference, and frontend for unified demo experience.

    Components:
    1. Training Thread: Runs DemoRunner in background
    2. Inference Session: a spawned child owning LiveInferenceServer (FastAPI WebSocket)
    3. Frontend Subprocess: Runs Vue dev server (npm run dev)

    All components coordinate for graceful shutdown on SIGINT/SIGTERM.
    """

    def __init__(
        self,
        config_dir: str,
        total_episodes: int,
        checkpoint_dir: str | None = None,
        inference_port: int = 8766,
        level_name: str = "L1_full_observability",
        *,
        world_roster: WorldRosterDeclaration,
        metrics_db: Path | None = None,
        rewind_to_sequence: int | None = None,
        inference_host: str = LOOPBACK_HOST,
        inference_extra_origins: Sequence[str] = (),
    ):
        """
        Initialize unified server.

        Args:
            config_dir: Authored experiment root or direct levels/<name> directory.
            total_episodes: Total number of episodes to train
            checkpoint_dir: Directory for checkpoints (auto-generated if None)
            inference_port: Port for inference WebSocket server
            world_roster: Explicit authored world identities in requested lane order.
            rewind_to_sequence: Discard later checkpoints and outputs before resuming.
            inference_host: Interface the viewer listens on; loopback unless explicitly widened.
            inference_extra_origins: Browser origins the viewer's CORS allows besides the frontend dev server's.
        """
        if not isinstance(world_roster, WorldRosterDeclaration):
            raise TypeError("UnifiedServer requires an explicit WorldRosterDeclaration")
        self.world_roster = world_roster
        entry = Path(config_dir).resolve()
        if entry.parent.name == "levels":
            if level_name != entry.name:
                raise CompilationError(
                    CompilationStage.PREFLIGHT.label,
                    [
                        CompilationMessage(
                            code=ErrorCode.DECLARATION_SCOPE,
                            message=f"Direct-level input selects '{entry.name}', conflicting with explicit level '{level_name}'.",
                            location=f"{entry}:1",
                        )
                    ],
                )
            self.config_dir = entry.parent.parent
            self.level_name = entry.name
        else:
            self.config_dir = entry
            self.level_name = level_name
        self._install_resolved_launch(resolve_launch(entry, level_name=level_name))
        self.total_episodes = total_episodes
        # This is the required constructor request, not evidence of a CLI flag.
        self.launch_request = MappingProxyType({"total_episodes": total_episodes})
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.metrics_db = metrics_db
        self.rewind_to_sequence = rewind_to_sequence
        self.inference_port = inference_port
        self.inference_host = inference_host
        self.inference_extra_origins = tuple(inference_extra_origins)

        # Component handles (initialized in start())
        self.training_thread: threading.Thread | None = None
        self.inference_session: InferenceSession | None = None

        # Shutdown coordination
        self.shutdown_requested = False
        self.training_completed_normally = False  # Track normal vs error completion
        self._training_error: Exception | None = None
        self._training_admission = threading.Event()
        self._file_handler: logging.FileHandler | None = None
        self._shutdown_lock = threading.Lock()
        self._cleanup_started = False

        logger.debug(
            f"UnifiedServer initialized with config_dir={self.config_dir}, "
            f"run_config={self.run_config_path}, "
            f"level={self.level_name}, episodes={total_episodes}, port={inference_port}"
        )

    def _install_resolved_launch(self, resolved: ResolvedLaunch) -> None:
        """Install the selected launch and its actual run declaration origin."""
        origin = resolved.declaration_origins[f"levels/{resolved.level_name}/run"]
        source_path, separator, source_line = origin.rpartition(":")
        if not separator or not source_line.isdecimal() or int(source_line) < 1 or not Path(source_path).is_absolute():
            raise ValueError("Resolved run origin must contain an absolute declaration path and authored line")
        self.config_dir = resolved.root
        self.level_name = resolved.level_name
        self.run_config_path = Path(source_path)
        self.run_config_origin = origin
        self.resolved_launch = resolved

    def _persist_config_snapshot(self, run_root: Path) -> None:
        """
        Copy the active config pack into the run directory for provenance.

        Args:
            run_root: Base directory for the current run (parent of checkpoints)
        """
        snapshot_dir = run_root / "config_snapshot"
        try:
            if snapshot_dir.exists():
                logger.debug("Config snapshot already exists at %s", snapshot_dir)
                return

            logger.info("Saving config snapshot to %s", snapshot_dir)
            shutil.copytree(self.config_dir, snapshot_dir)
        except Exception as exc:
            logger.warning("Failed to persist config snapshot: %s", exc, exc_info=logger.isEnabledFor(logging.DEBUG))

    def start(self) -> None:
        """
        Start all components and block until shutdown.

        This is the main entry point called from run_demo.py.
        It starts training, inference, and frontend, then blocks
        until a shutdown signal is received.
        """
        self._install_resolved_launch(resolve_launch(self.config_dir, level_name=self.level_name))
        logger.info("Starting unified server components...")

        try:
            # Determine checkpoint directory upfront (before any threads start)
            if self.checkpoint_dir is None:
                timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
                base_dir = self._determine_run_directory(timestamp)
                self.checkpoint_dir = base_dir / "checkpoints"
                logger.info(f"Auto-generated checkpoint dir: {self.checkpoint_dir}")

            if self.metrics_db is None:
                self.metrics_db = self.checkpoint_dir.parent / "metrics.db"
            if self.shutdown_requested:
                return

            # Phase 2: Start training thread
            logger.info("[Training] Starting background training...")
            self.training_thread = threading.Thread(
                target=self._run_training,
                name="TrainingThread",
                daemon=False,  # Explicit join required
            )
            self.training_thread.start()
            logger.info("[Training] Thread started")
            self._training_admission.wait()

            # Phase 3: Start inference server in background
            if not self.shutdown_requested:
                logger.info("[Inference] Starting WebSocket server...")
                self._start_inference()
                training_run = read_training_run(self.metrics_db)
                tensorboard_dir = training_event_directory(self.metrics_db, run_id=training_run.run_id)
                logger.info("Live viewer WebSocket: ws://%s:%s/ws", self.inference_host, self.inference_port)
                logger.info("Frontend: cd frontend && npm run dev")
                logger.info("Training metrics: tensorboard --logdir %s --bind_all", tensorboard_dir)
                logger.info("Press Ctrl+C to stop gracefully")

            # Block until shutdown requested
            while not self.shutdown_requested:
                time.sleep(1)

                # Check if training thread died unexpectedly (error condition)
                if self.training_thread and not self.training_thread.is_alive():
                    if not self.training_completed_normally:
                        logger.warning("[Training] Thread died unexpectedly!")
                        self.shutdown_requested = True

                process = self.inference_process
                if process is not None and process.exitcode is not None and not self.shutdown_requested:
                    raise RuntimeError(f"Live inference process exited unexpectedly with status {process.exitcode}")
        finally:
            self.stop()

        if self._training_error is not None:
            raise RuntimeError("Training failed during the demo") from self._training_error
        logger.info("UnifiedServer.start() exiting")

    def _load_run_config(self) -> RunConfig:
        """Read the selected run declaration from the admitted pack."""
        return self.resolved_launch.compiled.get_level(self.level_name).run

    def _determine_run_directory(self, timestamp: str) -> Path:
        """Determine the run directory from the launch envelope."""
        output_subdir = self._load_run_config().envelope.output_subdir
        level_name = self._sanitize_folder_name(output_subdir)
        if not level_name:
            raise ValueError(
                "run.envelope.output_subdir is present but empty after sanitisation; "
                "provide a non-empty value to name the run directory."
            )

        return Path("runs") / level_name / timestamp

    @staticmethod
    def _sanitize_folder_name(value: str) -> str:
        """
        Make a filesystem-safe folder name.

        Keeps alphanumerics, dash, underscore, and dot, replacing others with underscores.
        """
        sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")
        return sanitized

    def _setup_file_logging(self, run_dir: Path) -> None:
        """
        Add file handler to save logs to run directory.

        Args:
            run_dir: Base directory for the current run (e.g., runs/L0_0_minimal/2025-11-03_123456)
        """
        log_file = run_dir / "training.log"

        # Preflight opens the append handle before any sink changes. A judged reopen that repairs
        # an interrupted publication skips preflight, so open it here in that case.
        if self._file_handler is None:
            self._open_training_log(log_file)
        file_handler = self._file_handler
        assert file_handler is not None
        file_handler.setLevel(logging.INFO)

        # Use same format as console logging
        formatter = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        file_handler.setFormatter(formatter)

        # Add to root logger (captures all module logs)
        root_logger = logging.getLogger()
        root_logger.addHandler(file_handler)

        # Store handler for cleanup on shutdown
        self._file_handler = file_handler

        logger.info(f"📝 Logging to file: {log_file}")

    def _prepare_training_outputs(self) -> None:
        assert self.metrics_db is not None
        self._persist_config_snapshot(self.metrics_db.parent)
        self._setup_file_logging(self.metrics_db.parent)
        self._training_admission.set()

    def _preflight_training_outputs(self) -> None:
        assert self.metrics_db is not None
        log = self.metrics_db.parent / "training.log"
        try:
            mode = log.lstat().st_mode
        except FileNotFoundError:
            # A first launch names a fresh timestamped run directory; nothing exists to protect yet.
            log.parent.mkdir(parents=True, exist_ok=True)
            self._open_training_log(log)
            return
        if not stat.S_ISREG(mode):
            raise ValueError(f"Expected a regular training log: {log}")
        self._open_training_log(log)

    def _open_training_log(self, log: Path) -> None:
        # Hold the append handle before admission changes any sink: an unwritable log must
        # refuse while the run is still untouched, not after a rewind has cut it.
        self._file_handler = logging.FileHandler(log, mode="a", encoding="utf-8")

    def stop(self) -> None:
        """
        Gracefully stop all components.

        Shutdown sequence:
        1. Set shutdown flag
        2. Stop training thread (finish current episode)
        3. Stop inference server
        4. Stop frontend subprocess
        5. Wait for all to exit cleanly
        """
        with self._shutdown_lock:
            if self._cleanup_started:
                logger.debug("Shutdown already in progress")
                return

            self._cleanup_started = True
            self.shutdown_requested = True

        logger.info("Initiating graceful shutdown...")

        # Stop inference session (idempotent; reaps a failed child too)
        session = self.inference_session
        if session is not None:
            session.close()
            logger.info("[Inference] Viewer stopped (status %s)", self.inference_process.exitcode if self.inference_process else None)

        # Stop training thread last (may need to finish episode)
        if self.training_thread and self.training_thread.is_alive():
            logger.info("[Training] Stopping training thread...")
            if hasattr(self, "runner") and self.runner:
                self.runner.should_shutdown = True
            logger.info("[Training] Waiting for current episode to finish...")
            self.training_thread.join(timeout=30)
            if self.training_thread.is_alive():
                logger.warning("[Training] Thread did not stop within timeout!")
            else:
                logger.info("[Training] Thread stopped successfully")

        logger.info("All components stopped successfully")

        # Close file handler
        if self._file_handler is not None:
            self._file_handler.close()
            logging.getLogger().removeHandler(self._file_handler)

    def _run_training(self) -> None:
        """
        Training thread entry point.

        Creates DemoRunner and runs training loop.
        Assumes self.checkpoint_dir has been set by start() method.
        """
        try:
            logger.info("[Training] Initializing DemoRunner...")

            # Type narrowing: checkpoint_dir is guaranteed to be set by start()
            assert self.checkpoint_dir is not None, "checkpoint_dir must be set by start() before calling _run_training()"

            assert self.metrics_db is not None, "training requires an admitted metrics run"

            # Create DemoRunner (v2.1: config_dir is experiment root, level selection handled
            # by training config or external orchestrator; default to first level name here
            # is handled inside DemoRunner or by caller).
            # Call DemoRunner directly with typed arguments
            with DemoRunner(
                config_dir=str(self.config_dir),
                level_name=self.level_name,
                db_path=self.metrics_db,
                checkpoint_dir=str(self.checkpoint_dir),
                max_episodes=self.total_episodes,
                world_roster=self.world_roster,
                rewind_to_sequence=self.rewind_to_sequence,
            ) as runner:
                self.runner = runner
                runner.on_outputs_preflight = self._preflight_training_outputs
                runner.on_outputs_admitted = self._prepare_training_outputs
                if self.shutdown_requested:
                    return
                logger.info("[Training] Starting training loop...")
                runner.run()
            logger.info("[Training] Training loop completed normally")

            # Mark as normal completion
            self.training_completed_normally = True

        except Exception as e:
            self._training_error = e
            logger.error(f"[Training] Error in training thread: {e}")
            logger.exception("Full traceback:")
        finally:
            self.shutdown_requested = True
            self._training_admission.set()

    @property
    def inference_process(self) -> BaseProcess | None:
        """The viewer session's child process, once started."""
        return None if self.inference_session is None else self.inference_session.process

    def _start_inference(self) -> None:
        """Spawn the viewer child and return at once; the main loop watches its exit status."""
        if self.checkpoint_dir is None or self.metrics_db is None:
            raise RuntimeError("Inference requires an admitted checkpoint directory and metrics run")
        session = InferenceSession(
            self.checkpoint_dir,
            self.config_dir,
            self.level_name,
            self.total_episodes,
            self.inference_port,
            self.metrics_db,
            host=self.inference_host,
            extra_origins=self.inference_extra_origins,
        )
        # Published before spawning, so a concurrent stop() reaps the child whatever state it is in.
        self.inference_session = session
        session.start()

    def _start_frontend(self) -> None:
        """
        Start frontend subprocess.

        Runs 'npm run dev' in frontend directory.
        """
        try:
            import subprocess

            # Find frontend directory (project root / frontend)
            frontend_dir = Path(__file__).parent.parent.parent.parent / "frontend"

            if not frontend_dir.exists():
                logger.warning(f"[Frontend] Directory not found: {frontend_dir}")
                logger.warning("[Frontend] Skipping frontend startup")
                return

            # Check if npm is available
            try:
                subprocess.run(["npm", "--version"], capture_output=True, check=True)
            except subprocess.CalledProcessError, FileNotFoundError:
                logger.warning("[Frontend] npm not found in PATH")
                logger.warning("[Frontend] Skipping frontend startup")
                return

            logger.info(f"[Frontend] Starting npm run dev in {frontend_dir}...")

            # Start frontend process
            self.frontend_process = subprocess.Popen(
                ["npm", "run", "dev"],
                cwd=frontend_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,  # Line-buffered
            )

            # Wait for server to be ready (look for "Local:" in output)
            ready = False
            timeout_counter = 0.0  # Use float to match time.sleep increment
            max_timeout = 30  # 30 seconds
            detected_port: int | None = None  # Extract port from npm output

            while not ready and timeout_counter < max_timeout:
                if self.frontend_process.poll() is not None:
                    logger.error("[Frontend] Process died during startup!")
                    return

                # Read output line by line (non-blocking-ish)
                # Type check: stdout is guaranteed to be IO[str] by Popen text=True
                if self.frontend_process.stdout is None:
                    logger.error("[Frontend] stdout is None, cannot read output")
                    return

                line = self.frontend_process.stdout.readline()
                if line:
                    logger.debug(f"[Frontend] {line.strip()}")
                    # Extract port from output like "Local:   http://localhost:5173/"
                    if "Local:" in line and "localhost:" in line:
                        import re

                        port_match = re.search(r"localhost:(\d+)", line)
                        if port_match:
                            detected_port = int(port_match.group(1))
                            ready = True
                            break

                time.sleep(0.1)
                timeout_counter += 0.1

            if ready and detected_port:
                logger.info(f"[Frontend] Dev server ready at http://localhost:{detected_port}")
                # Note: Browser auto-open removed - user can manually navigate to URL
                # Future: Add --open-browser CLI flag if needed
            else:
                logger.warning("[Frontend] Server did not become ready within timeout")

        except Exception as e:
            logger.error(f"[Frontend] Error starting subprocess: {e}")
            logger.exception("Full traceback:")

    def _stop_frontend(self) -> None:
        """
        Stop frontend subprocess gracefully.

        Sends SIGTERM and waits for clean exit.
        """
        if not self.frontend_process:
            return

        try:
            import subprocess

            logger.info("[Frontend] Sending SIGTERM to subprocess...")
            self.frontend_process.terminate()

            try:
                self.frontend_process.wait(timeout=5)
                logger.info("[Frontend] Subprocess terminated cleanly")
            except subprocess.TimeoutExpired:
                logger.warning("[Frontend] Subprocess did not stop, sending SIGKILL...")
                self.frontend_process.kill()
                self.frontend_process.wait()
                logger.info("[Frontend] Subprocess killed")
        except Exception as e:
            logger.error(f"[Frontend] Error stopping subprocess: {e}")
