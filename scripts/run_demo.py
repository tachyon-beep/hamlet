#!/usr/bin/env python3
"""Train on one level of a config pack and serve the live viewer's WebSocket backend.

Usage:
    uv run python scripts/run_demo.py --config configs/default_curriculum \
        --level L1_full_observability --episodes 10000 --inference-port 8766

``--run-seed`` and ``--episodes`` override the level's declared ``run.identity.seed`` and this
launch's episode bound without editing the pack. The run records both, overridden or not.
"""

import argparse
import logging
import signal
import sys
from pathlib import Path
from typing import get_args

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from townlet.supported_system import SUPPORTED, UNSUPPORTED_SYSTEM

if not SUPPORTED:
    sys.exit(UNSUPPORTED_SYSTEM)

from townlet.config.resolved_launch import resolve_launch
from townlet.config.run_config import MAX_RUN_COUNT, MAX_RUN_SEED
from townlet.demo.policy_transfer import PolicyTransfer
from townlet.demo.training_feed import DEFAULT_FEED_BYTES, MIN_FEED_BYTES, FeedRequest
from townlet.demo.unified_server import UnifiedServer
from townlet.demo.viewer_access import FRONTEND_DEV_ORIGINS, LOOPBACK_HOST
from townlet.demo.viewer_frames import VIEWS
from townlet.training.transfer import ParameterPolicy, StatePolicy

# Configure logging
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Townlet training with a live inference server for the viewer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Start training + inference (then run frontend separately) for a given level
  uv run python scripts/run_demo.py --config configs/default_curriculum \\
      --level L1_full_observability --episodes 10000 --inference-port 8766
  # In another terminal: cd frontend && npm run dev

  # Resume from checkpoint
  uv run python scripts/run_demo.py --config configs/default_curriculum --level L1_full_observability \\
      --checkpoint-dir "$CHECKPOINT_ROOT" --metrics-db "$METRICS_DB" --inference-port 8766

  # Custom inference port
  uv run python scripts/run_demo.py --config configs/default_curriculum --level L1_full_observability \\
      --episodes 5000 --inference-port 8800

  # A short run on another seed, without editing the pack (resume with the same --run-seed)
  uv run python scripts/run_demo.py --config configs/default_curriculum --level L1_full_observability \\
      --run-seed 7 --episodes 200 --inference-port 8766

Note:
  Frontend runs separately for better stability and Vue HMR support.
  Start frontend with: cd frontend && npm run dev
""",
    )

    # Required arguments
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Config pack directory (e.g., configs/default_curriculum)",
    )

    parser.add_argument(
        "--level",
        type=str,
        required=True,
        help="Curriculum level name to run",
    )

    parser.add_argument(
        "--episodes",
        type=int,
        help="Stop this launch after this many completed episodes (default: the level's run.identity.episodes). "
        "The declared horizon is unchanged; pass a larger value on resume to extend the run.",
    )

    parser.add_argument(
        "--run-seed",
        type=int,
        help="Train on this run seed in place of the level's run.identity.seed (default: the declared seed). "
        "The pack is unchanged and the run records the override; resume with the same --run-seed.",
    )

    # Optional arguments
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        help="Directory for checkpoints. If not provided, auto-generated in runs/ structure",
    )

    parser.add_argument(
        "--inference-port",
        type=int,
        required=True,
        help="Port for inference WebSocket server",
    )

    parser.add_argument(
        "--inference-host",
        default=LOOPBACK_HOST,
        help=f"Interface the inference server listens on (default {LOOPBACK_HOST}, loopback only). "
        "Pass 0.0.0.0 to listen on every interface.",
    )
    parser.add_argument(
        "--inference-allow-origin",
        dest="inference_allow_origins",
        action="append",
        default=[],
        metavar="ORIGIN",
        help=f"Add a browser origin to the inference server's CORS allow-list (repeatable). "
        f"Always allowed: {', '.join(FRONTEND_DEV_ORIGINS)}.",
    )
    parser.add_argument(
        "--inference-view",
        choices=VIEWS,
        default="operator",
        help="Who watches: operator (everything, the default) or participant (only what the agent itself may know)",
    )
    parser.add_argument(
        "--watch-world",
        metavar="WORLD_ID",
        help="Let the viewer follow this world while it trains. Training is the same with and without it.",
    )
    parser.add_argument(
        "--feed-bytes",
        type=int,
        help=f"Fixed size of the followed world's feed. It keeps the newest decisions (default {DEFAULT_FEED_BYTES}). Needs --watch-world.",
    )
    parser.add_argument(
        "--max-world-steps", type=int, help="Cumulative live transitions including the accepted save. Each vector tick must fit."
    )
    parser.add_argument("--metrics-db", type=Path, help="Metrics database selecting the run within the checkpoint root")
    parser.add_argument(
        "--rewind-to-sequence",
        type=int,
        help="Resume from this verified checkpoint sequence and discard later checkpoints and outputs",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug-level logging for troubleshooting")

    transfer = parser.add_argument_group("Policy transfer", "Supply all six options to start a new run with a trusted local policy.")
    inputs = (
        transfer.add_argument("--transfer-checkpoint", type=Path, help="Published source checkpoint (.pt) with its SHA-256 sidecar"),
        transfer.add_argument("--source-db", type=Path, help="Source metrics database with its run declaration"),
        transfer.add_argument("--source-config", type=Path, help="Source pack or config_snapshot directory"),
        transfer.add_argument("--source-level", help="Level that produced the checkpoint"),
        transfer.add_argument("--parameter-policy", choices=get_args(ParameterPolicy), help="Require a full match or allow partial loads"),
        transfer.add_argument("--state-policy", choices=get_args(StatePolicy), help="Reset or retain compatible receiving learner state"),
    )
    args = parser.parse_args()
    if args.episodes is not None and not 0 <= args.episodes <= MAX_RUN_COUNT:
        parser.error(f"--episodes must be non-negative and at most {MAX_RUN_COUNT}")
    if args.max_world_steps is not None and not 0 < args.max_world_steps <= MAX_RUN_COUNT:
        parser.error(f"--max-world-steps must be positive and at most {MAX_RUN_COUNT}")
    if args.run_seed is not None and not 0 <= args.run_seed <= MAX_RUN_SEED:
        parser.error(f"--run-seed must be non-negative and at most {MAX_RUN_SEED}")
    if args.feed_bytes is not None and args.watch_world is None:
        parser.error("--feed-bytes needs --watch-world")
    if args.feed_bytes is not None and args.feed_bytes < MIN_FEED_BYTES:
        parser.error(f"--feed-bytes must be at least {MIN_FEED_BYTES}")
    missing = [option.option_strings[0] for option in inputs if getattr(args, option.dest) is None]
    if len(missing) < len(inputs):
        if missing:
            parser.error(f"policy transfer also requires {', '.join(missing)}")
        if args.rewind_to_sequence is not None:
            parser.error("policy transfer starts a new training run and cannot use --rewind-to-sequence")
    return args


def main():
    """Main entry point."""
    args = parse_args()

    # Set debug logging if requested
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("Debug logging enabled")

    # The compiler owns declaration transport and located selection diagnostics.
    try:
        resolved = resolve_launch(Path(args.config), level_name=args.level)
    except Exception as error:
        logger.error("Failed to resolve launch: %s", error)
        if args.debug:
            logger.exception("Full traceback:")
        sys.exit(1)

    config_dir = resolved.root
    level_name = resolved.level_name
    run_origin = resolved.declaration_origins[f"levels/{level_name}/run"]
    authored = resolved.compiled.get_level(resolved.level_name).run.identity
    authored_episodes = authored.episodes
    # Preserve the explicit runtime request without changing the authored DTO.
    total_episodes = args.episodes
    if total_episodes is None:
        total_episodes = authored_episodes

    # Print startup banner
    logger.info("=" * 60)
    logger.info("Unified Demo Server Starting")
    logger.info("=" * 60)
    logger.info(f"Experiment Root: {config_dir}")
    logger.info(f"Level: {level_name}")
    logger.info("Run declaration: %s", run_origin)
    logger.info("Authored Episodes: %s", authored_episodes)
    if args.episodes is not None:
        logger.info(f"Episodes: {total_episodes} (from --episodes flag)")
    else:
        logger.info(f"Episodes: {total_episodes} (from run.identity.episodes)")
    logger.info("Authored Seed: %s", authored.seed)
    if args.run_seed is not None:
        logger.info(f"Seed: {args.run_seed} (from --run-seed flag)")
    else:
        logger.info(f"Seed: {authored.seed} (from run.identity.seed)")
    if args.checkpoint_dir:
        logger.info(f"Checkpoint Dir: {args.checkpoint_dir}")
    else:
        logger.info("Checkpoint Dir: Auto-generated in runs/ structure")
    logger.info(f"Inference Server: {args.inference_host}:{args.inference_port}")
    logger.info("Note: Frontend runs separately (cd frontend && npm run dev)")
    logger.info("=" * 60)

    # Create unified server
    try:
        transfer = None
        if args.transfer_checkpoint is not None:
            transfer = PolicyTransfer(
                checkpoint=args.transfer_checkpoint,
                source_db=args.source_db,
                source_config=args.source_config,
                source_level=args.source_level,
                parameter_policy=args.parameter_policy,
                state_policy=args.state_policy,
            )
        server = UnifiedServer(
            config_dir=resolved,
            # None when --episodes was not given: the run records that nothing was overridden.
            total_episodes=args.episodes,
            max_environment_steps=args.max_world_steps,
            checkpoint_dir=args.checkpoint_dir,
            inference_port=args.inference_port,
            level_name=level_name,
            metrics_db=args.metrics_db,
            rewind_to_sequence=args.rewind_to_sequence,
            transfer=transfer,
            inference_host=args.inference_host,
            inference_extra_origins=tuple(args.inference_allow_origins),
            inference_view=args.inference_view,
            training_feed=(
                None
                if args.watch_world is None
                else FeedRequest(args.watch_world, DEFAULT_FEED_BYTES if args.feed_bytes is None else args.feed_bytes)
            ),
        )
        if args.run_seed is not None:
            server.select_run_seed(args.run_seed)
    except Exception as e:
        logger.error(f"Failed to create UnifiedServer: {e}")
        if args.debug:
            logger.exception("Full traceback:")
        sys.exit(1)

    # Register signal handlers for graceful shutdown with escalation
    shutdown_count = [0]  # Mutable container to track shutdown attempts

    def signal_handler(signum, frame):
        """Handle SIGINT (Ctrl+C) and SIGTERM with escalating response."""
        shutdown_count[0] += 1
        signal_name = signal.Signals(signum).name

        if shutdown_count[0] == 1:
            # First signal: graceful shutdown
            logger.info(f"\nShutdown signal received ({signal_name}). Gracefully stopping...")
            logger.info("(Press Ctrl+C again to force immediate exit)")
            server.stop()
        elif shutdown_count[0] == 2:
            # Second signal: warn but continue graceful shutdown
            logger.warning("\nSecond shutdown signal received. Waiting for training thread to finish current episode...")
            logger.warning("(Press Ctrl+C again to force immediate exit)")
        else:
            # Third+ signal: immediate exit
            logger.error("\nForce shutdown! Exiting immediately without cleanup.")
            sys.exit(1)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Start the server (blocks until shutdown)
    result = None
    try:
        result = server.start()
    except KeyboardInterrupt:
        # Already handled by signal handler
        pass
    except Exception as e:
        logger.error(f"Unexpected error during server operation: {e}")
        if args.debug:
            logger.exception("Full traceback:")
        server.stop()
        sys.exit(1)

    # Clean exit
    logger.info("=" * 60)
    logger.info("All systems stopped. Goodbye!")
    logger.info("=" * 60)
    sys.exit(result.exit_code if result is not None else 0)


if __name__ == "__main__":
    main()
