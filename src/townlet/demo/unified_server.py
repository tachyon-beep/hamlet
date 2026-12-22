"""
Unified Server Orchestrator

Coordinates training and the live viewer.

Architecture:
- Training runs in background thread
- The viewer is an InferenceSession: a spawned child owns the policy, viewer worlds and
  RNG and serves the public websocket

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
from tempfile import TemporaryDirectory
from types import MappingProxyType

from townlet.config.resolved_launch import ResolvedLaunch, resolve_launch
from townlet.config.run_config import MAX_RUN_COUNT, RunConfig

# Import DemoRunner at module level to avoid atexit threading issues on Python 3.13 and later
# (importing TensorBoard/TensorFlow in background threads triggers atexit registration errors)
from townlet.demo.inference_worker import InferenceSession
from townlet.demo.policy_transfer import PolicyTransfer
from townlet.demo.run_identity import read_training_run, training_event_directory
from townlet.demo.runner import DemoRunner
from townlet.demo.training_feed import FeedRequest
from townlet.demo.viewer_access import LOOPBACK_HOST
from townlet.demo.viewer_frames import View
from townlet.training.accounting import TrainingResult
from townlet.universe.declarations import DeclarationStore, config_documents

logger = logging.getLogger(__name__)


class UnifiedServer:
    """
    Orchestrates training and inference for the unified demo; the frontend runs separately.

    Components:
    1. Training Thread: Runs DemoRunner in background
    2. Inference Session: a spawned child owning LiveInferenceServer (FastAPI WebSocket)

    All components coordinate for graceful shutdown on SIGINT/SIGTERM.
    """

    def __init__(
        self,
        config_dir: str | ResolvedLaunch,
        total_episodes: int | None,
        checkpoint_dir: str | None = None,
        inference_port: int = 8766,
        level_name: str = "L1_full_observability",
        *,
        metrics_db: Path | None = None,
        max_environment_steps: int | None = None,
        rewind_to_sequence: int | None = None,
        transfer: PolicyTransfer | None = None,
        inference_host: str = LOOPBACK_HOST,
        inference_extra_origins: Sequence[str] = (),
        inference_view: View = "operator",
        training_feed: FeedRequest | None = None,
    ):
        """
        Initialize unified server.

        Args:
            config_dir: Authored experiment root, direct levels/<name> directory or the CLI selection.
            total_episodes: Explicit episode bound for this launch; None stops at the level's
                declared ``run.identity.episodes``.
            checkpoint_dir: Directory for checkpoints (auto-generated if None)
            inference_port: Port for inference WebSocket server
            rewind_to_sequence: Discard later checkpoints and outputs before resuming.
            transfer: Install a donor policy when starting a new run.
            inference_host: Interface the viewer listens on; loopback unless explicitly widened.
            inference_extra_origins: Browser origins the viewer's CORS allows besides the frontend dev server's.
            inference_view: Who watches: ``operator`` (everything) or ``participant`` (what the agent itself may know).
            training_feed: Let the viewer follow one world of training, within a fixed number of bytes.
        """
        if isinstance(config_dir, ResolvedLaunch):
            resolved = config_dir
            if resolved.level_name != level_name:
                raise ValueError(f"Launch selects {resolved.level_name!r}, conflicting with explicit level {level_name!r}")
        else:
            resolved = resolve_launch(Path(config_dir), level_name=level_name)
        if total_episodes is not None and (type(total_episodes) is not int or not 0 <= total_episodes <= MAX_RUN_COUNT):
            raise ValueError(f"total_episodes must be a non-negative integer or None (at most {MAX_RUN_COUNT})")
        if max_environment_steps is not None and (type(max_environment_steps) is not int or not 0 < max_environment_steps <= MAX_RUN_COUNT):
            raise ValueError(f"max_environment_steps must be a positive integer or None (at most {MAX_RUN_COUNT})")
        self.max_environment_steps = max_environment_steps
        self.launch_request = MappingProxyType({"total_episodes": total_episodes})
        self.run_seed: int | None = None
        self._install_resolved_launch(resolved)
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.metrics_db = metrics_db
        self.rewind_to_sequence = rewind_to_sequence
        self.transfer = transfer
        self.inference_port = inference_port
        self.inference_host = inference_host
        self.inference_extra_origins = tuple(inference_extra_origins)
        self.inference_view: View = inference_view
        self.training_feed = training_feed

        # Component handles (initialized in start())
        self.training_thread: threading.Thread | None = None
        self.inference_session: InferenceSession | None = None

        # Shutdown coordination
        self.shutdown_requested = False
        self.training_completed_normally = False  # Track normal vs error completion
        self._training_error: Exception | None = None
        self._training_admission = threading.Event()
        self._snapshot_dir: Path | None = None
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
        if self.run_seed is not None:
            resolved.compiled.with_run_seed(resolved.level_name, self.run_seed)
        requested = self.launch_request["total_episodes"]
        if requested is None:
            self.total_episodes = resolved.compiled.get_level(resolved.level_name).run.identity.episodes
        else:
            self.total_episodes = requested
        self.config_dir = resolved.root
        self.level_name = resolved.level_name
        self.run_config_path = Path(source_path)
        self.run_config_origin = origin
        self.resolved_launch = resolved

    def select_run_seed(self, seed: int) -> None:
        """Train this launch, and serve its viewer, on an explicit seed in place of the declared one.

        Call once, before ``start()``. The pack and its snapshot keep the declared seed; the
        run's launch record states the override (see ``DemoRunner.select_run_seed``).
        """
        if self.run_seed is not None or self.training_thread is not None:
            raise RuntimeError("A run seed is selected once, before the server starts")
        # Refuse an invalid seed here, before any thread or output exists.
        self.resolved_launch.compiled.with_run_seed(self.level_name, seed)
        self.run_seed = seed

    def _persist_config_snapshot(self, run_root: Path) -> Path:
        """Publish the launch declarations atomically, preserving earlier configurations."""
        expected = self.resolved_launch.compiled.metadata.config_hash
        snapshot = run_root / "config_snapshot"
        if snapshot.exists():
            if DeclarationStore.discover(snapshot).config_hash() == expected:
                return snapshot
            # Resume permits changes to the envelope and evaluation protocol.
            snapshot = run_root / f"config_snapshot-{expected}"
            if snapshot.exists():
                if DeclarationStore.discover(snapshot).config_hash() != expected:
                    raise ValueError(f"Stored config snapshot disagrees with its hash: {snapshot}")
                return snapshot

        run_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=run_root, prefix=".snapshot-") as staging:
            candidate = Path(staging) / "pack"
            for source in config_documents(self.config_dir):
                target = candidate / source.relative_to(self.config_dir)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
            if DeclarationStore.discover(candidate).config_hash() != expected:
                raise ValueError("Config snapshot differs from the compiled launch. The pack changed during startup.")
            candidate.rename(snapshot)
        return snapshot

    def start(self) -> TrainingResult | None:
        """
        Start all components and block until shutdown.

        This is the main entry point called from run_demo.py.
        It starts training and inference (the frontend is started by hand), then blocks
        until a shutdown signal is received.
        """
        admitted = resolve_launch(self.config_dir, level_name=self.level_name)
        if admitted.compiled.metadata.config_hash != self.resolved_launch.compiled.metadata.config_hash:
            logger.warning("Pack changed before startup. Rechecking the selected level and applying overrides to the new declarations.")
        self._install_resolved_launch(admitted)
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
                return None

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
        return self.runner.result if self.training_completed_normally else None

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
        if self._snapshot_dir is None:
            # Repair of a judged run can reopen outputs without ordinary preflight.
            self._snapshot_dir = self._persist_config_snapshot(self.metrics_db.parent)
        self._setup_file_logging(self.metrics_db.parent)
        logger.info("Launch configuration saved in %s", self._snapshot_dir.name)
        self._training_admission.set()

    def _preflight_training_outputs(self) -> None:
        assert self.metrics_db is not None
        log = self.metrics_db.parent / "training.log"
        try:
            mode = log.lstat().st_mode
        except FileNotFoundError:
            # A fresh snapshot creates the run directory. Do not create a log on a failed copy.
            self._snapshot_dir = self._persist_config_snapshot(log.parent)
            self._open_training_log(log)
            return
        if not stat.S_ISREG(mode):
            raise ValueError(f"Expected a regular training log: {log}")
        # Refuse an unwritable log before publishing a new snapshot on resume.
        # Both checks must finish before a rewind can truncate its sinks.
        self._open_training_log(log)
        self._snapshot_dir = self._persist_config_snapshot(log.parent)

    def _open_training_log(self, log: Path) -> None:
        # Hold the append handle before admission changes any sink: an unwritable log must
        # refuse while the run is still untouched, not after a rewind has cut it.
        self._file_handler = logging.FileHandler(log, mode="a", encoding="utf-8")

    def stop(self) -> None:
        """
        Gracefully stop all components.

        Shutdown sequence:
        1. Set shutdown flag
        2. Stop the training thread and discard its open episode
        3. Stop inference server
        4. Wait for all to exit cleanly
        """
        with self._shutdown_lock:
            if self._cleanup_started:
                logger.debug("Shutdown already in progress")
                return

            self._cleanup_started = True
            self.shutdown_requested = True

        logger.info("Initiating graceful shutdown...")

        # Training first. The viewer then tells its spectators that the source ended and what was discarded.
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

        # Stop inference session (idempotent; reaps a failed child too)
        session = self.inference_session
        if session is not None:
            session.close()
            logger.info("[Inference] Viewer stopped (status %s)", self.inference_process.exitcode if self.inference_process else None)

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

            # Pass the experiment root and the selected level to DemoRunner.
            with DemoRunner(
                config_dir=str(self.config_dir),
                level_name=self.level_name,
                db_path=self.metrics_db,
                checkpoint_dir=str(self.checkpoint_dir),
                max_episodes=self.launch_request["total_episodes"],
                max_environment_steps=self.max_environment_steps,
                rewind_to_sequence=self.rewind_to_sequence,
                transfer=self.transfer,
                training_feed=self.training_feed,
            ) as runner:
                if self.run_seed is not None:
                    runner.select_run_seed(self.run_seed)
                if runner.compiled.metadata.config_hash != self.resolved_launch.compiled.metadata.config_hash:
                    raise ValueError("Config changed between server and training launch")
                self.runner = runner
                runner.on_outputs_preflight = self._preflight_training_outputs
                runner.on_outputs_admitted = self._prepare_training_outputs
                if self.shutdown_requested:
                    return
                logger.info("[Training] Preparing training run...")
                runner.run()
            logger.info("[Training] Training thread finished")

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
            # Training publishes a verified snapshot. A standalone viewer selects a pack directly.
            self._snapshot_dir if self._snapshot_dir is not None else self.config_dir,
            self.level_name,
            self.total_episodes,
            self.inference_port,
            self.metrics_db,
            host=self.inference_host,
            extra_origins=self.inference_extra_origins,
            run_seed=self.run_seed,
            view=self.inference_view,
            watch_world=None if self.training_feed is None else self.training_feed.world_id,
        )
        # Published before spawning, so a concurrent stop() reaps the child whatever state it is in.
        self.inference_session = session
        session.start()
