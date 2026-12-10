#!/usr/bin/env python3
"""Train on one level of a config pack and serve the live viewer's WebSocket backend.

Usage:
    python scripts/run_demo.py --world-roster world-roster.json --config configs/default_curriculum \
        --level L1_full_observability --episodes 10000 --inference-port 8766
"""

import argparse
import json
import logging
import signal
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from townlet.config.resolved_launch import resolve_launch
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.unified_server import UnifiedServer
from townlet.demo.viewer_access import FRONTEND_DEV_ORIGINS, LOOPBACK_HOST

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
  python run_demo.py --world-roster world-roster.json --config configs/default_curriculum \\
      --level L1_full_observability --episodes 10000 --inference-port 8766
  # In another terminal: cd frontend && npm run dev

  # Resume from checkpoint
  python run_demo.py --world-roster world-roster.json --config configs/default_curriculum --level L1_full_observability \\
      --checkpoint-dir "$CHECKPOINT_ROOT" --metrics-db "$METRICS_DB" --inference-port 8766

  # Custom inference port
  python run_demo.py --world-roster world-roster.json --config configs/default_curriculum --level L1_full_observability \\
      --episodes 5000 --inference-port 8800

Note:
  Frontend runs separately for better stability and Vue HMR support.
  Start frontend with: cd frontend && npm run dev
""",
    )

    # Required arguments
    parser.add_argument(
        "--world-roster",
        type=Path,
        required=True,
        help="Authored world-roster-v1 JSON declaration for the selected training run",
    )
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
        help="Total number of training episodes to run (default: read from config YAML)",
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
    parser.add_argument("--metrics-db", type=Path, help="Metrics database selecting the run within the checkpoint root")
    parser.add_argument(
        "--rewind-to-sequence",
        type=int,
        help="Resume from this verified checkpoint sequence and discard later checkpoints and outputs",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug-level logging for troubleshooting")

    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()

    # Set debug logging if requested
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("Debug logging enabled")

    # The compiler owns declaration transport and located selection diagnostics.
    try:
        world_roster = WorldRosterDeclaration.from_dict(json.loads(args.world_roster.read_bytes()))
        resolved = resolve_launch(Path(args.config), level_name=args.level)
    except Exception as error:
        logger.error("Failed to resolve launch: %s", error)
        if args.debug:
            logger.exception("Full traceback:")
        sys.exit(1)

    config_dir = resolved.root
    level_name = resolved.level_name
    run_origin = resolved.declaration_origins[f"levels/{level_name}/run"]
    authored_episodes = resolved.compiled.get_level(resolved.level_name).run.identity.episodes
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
    if args.checkpoint_dir:
        logger.info(f"Checkpoint Dir: {args.checkpoint_dir}")
    else:
        logger.info("Checkpoint Dir: Auto-generated in runs/ structure")
    logger.info(f"Inference Server: {args.inference_host}:{args.inference_port}")
    logger.info("Note: Frontend runs separately (cd frontend && npm run dev)")
    logger.info("=" * 60)

    # Create unified server
    try:
        server = UnifiedServer(
            config_dir=str(config_dir),
            total_episodes=total_episodes,
            checkpoint_dir=args.checkpoint_dir,
            inference_port=args.inference_port,
            level_name=level_name,
            world_roster=world_roster,
            metrics_db=args.metrics_db,
            rewind_to_sequence=args.rewind_to_sequence,
            inference_host=args.inference_host,
            inference_extra_origins=tuple(args.inference_allow_origins),
        )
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
    try:
        server.start()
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
    sys.exit(0)


if __name__ == "__main__":
    main()
