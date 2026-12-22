"""
Command-line interface for episode recording tools.

Usage:
    python -m townlet.recording export EPISODE --run-id RUN_ID --lane 0 --database demo.db \
        --recordings CHECKPOINT_RUN_NAMESPACE --output output.mp4
    python -m townlet.recording batch --run-id RUN_ID --lane 0 --database demo.db \
        --recordings CHECKPOINT_RUN_NAMESPACE --output-dir videos/

Pass ``--config PACK`` to draw with that pack's declared labels and colours.
"""

import argparse
import logging
import math
import sys
from pathlib import Path
from typing import Any

from townlet.config.presentation_config import PresentationConfig
from townlet.universe.errors import CompilationError

logger = logging.getLogger(__name__)


# The video exporter needs the `recording` extra. It is imported when an export runs, so that
# --help works without the extra and a missing package is reported in a sentence.
def export_episode_video(**kwargs: Any) -> bool:
    from townlet.recording.video_export import export_episode_video as export

    return export(**kwargs)


def batch_export_videos(**kwargs: Any) -> int:
    from townlet.recording.video_export import batch_export_videos as export

    return export(**kwargs)


def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {text}")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive finite number, got {text}")
    return value


def configure_logging(*, verbose: bool) -> None:
    """Warnings and errors by default; ``--verbose`` adds progress. Configured once, in ``main``.

    The level is set on the root logger directly: ``basicConfig`` is a no-op when a handler is
    already installed, and ``force`` would remove handlers the caller owns.
    """
    logging.basicConfig(format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    logging.getLogger().setLevel(logging.INFO if verbose else logging.WARNING)


def _add_config(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=Path,
        help="Pack whose declared presentation supplies labels and colours. Without it, colours are neutral.",
    )


def _presentation(pack: Path | None) -> PresentationConfig | None:
    """The pack's declared presentation. Says why whenever the video will be neutral."""
    if pack is None:
        print("Colours are neutral: no presentation was given. Pass --config PACK to use a pack's declared presentation.")
        return None
    from townlet.universe.compiler import UniverseCompiler

    presentation = UniverseCompiler().compile(pack, write_cache=False).presentation
    if presentation is None:
        print(f"Colours are neutral: {pack} declares no presentation.")
    return presentation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export episode recordings to MP4 video")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Single episode export
    export_parser = subparsers.add_parser("export", help="Export single episode to MP4")
    export_parser.add_argument("--run-id", type=str, required=True, help="Training run that owns the recording")
    export_parser.add_argument(
        "--lane", type=int, required=True, help="Recorded world lane: the run's declared run.envelope.recording.lane"
    )
    export_parser.add_argument("episode_id", type=int, help="Episode ID to export")
    export_parser.add_argument("--database", required=True, type=Path, help="Path to demo database")
    export_parser.add_argument(
        "--recordings",
        required=True,
        type=Path,
        help="Base for indexed recording paths (the checkpoint run namespace for DemoRunner)",
    )
    export_parser.add_argument("--output", required=True, type=Path, help="Output MP4 file path")
    export_parser.add_argument("--fps", type=_positive_int, default=30, help="Frames per second (default: 30)")
    export_parser.add_argument(
        "--speed",
        type=_positive_float,
        default=1.0,
        help="Playback speed multiplier (default: 1.0)",
    )
    export_parser.add_argument(
        "--dpi",
        type=int,
        default=100,
        help="DPI for rendering (100=1600×900, 150=2400×1350, default: 100)",
    )
    export_parser.add_argument(
        "--style",
        choices=["dark", "light"],
        default="dark",
        help="Visual style (default: dark)",
    )
    _add_config(export_parser)
    export_parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose logging")

    # Batch export
    batch_parser = subparsers.add_parser("batch", help="Batch export multiple episodes")
    batch_parser.add_argument("--run-id", type=str, required=True, help="Training run that owns the recording")
    batch_parser.add_argument("--lane", type=int, required=True, help="Recorded world lane: the run's declared run.envelope.recording.lane")
    batch_parser.add_argument("--database", required=True, type=Path, help="Path to demo database")
    batch_parser.add_argument(
        "--recordings",
        required=True,
        type=Path,
        help="Base for indexed recording paths (the checkpoint run namespace for DemoRunner)",
    )
    batch_parser.add_argument("--output-dir", required=True, type=Path, help="Output directory for MP4 files")
    batch_parser.add_argument("--stage", type=int, help="Filter by curriculum stage")
    batch_parser.add_argument("--reason", type=str, help="Filter by recording reason")
    batch_parser.add_argument("--min-reward", type=float, help="Minimum reward threshold")
    batch_parser.add_argument("--max-reward", type=float, help="Maximum reward threshold")
    batch_parser.add_argument("--limit", type=int, default=100, help="Maximum number of videos (default: 100)")
    batch_parser.add_argument("--fps", type=_positive_int, default=30, help="Frames per second (default: 30)")
    batch_parser.add_argument(
        "--speed",
        type=_positive_float,
        default=1.0,
        help="Playback speed multiplier (default: 1.0)",
    )
    batch_parser.add_argument(
        "--dpi",
        type=int,
        default=100,
        help="DPI for rendering (100=1600×900, 150=2400×1350, default: 100)",
    )
    batch_parser.add_argument(
        "--style",
        choices=["dark", "light"],
        default="dark",
        help="Visual style (default: dark)",
    )
    _add_config(batch_parser)
    batch_parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose logging")

    args = parser.parse_args(argv)
    configure_logging(verbose=getattr(args, "verbose", False))

    if args.command is None:
        parser.print_help()
        return 1

    try:
        import townlet.recording.video_export  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name is None or exc.name.partition(".")[0] not in ("matplotlib", "PIL"):
            raise
        logger.error(
            "Video export needs matplotlib and Pillow, and %s is not installed. Install the `recording` extra "
            "(in a clone: uv sync --all-extras). Export also needs the ffmpeg program on PATH.",
            exc.name,
        )
        return 1

    try:
        presentation = _presentation(args.config)
    except (CompilationError, OSError, ValueError) as exc:
        logger.error("Could not read the presentation of %s: %s", args.config, exc)
        return 1

    if args.command == "export":
        # Single episode export
        success = export_episode_video(
            episode_id=args.episode_id,
            database_path=args.database,
            run_id=args.run_id,
            lane=args.lane,
            recordings_base_dir=args.recordings,
            output_path=args.output,
            fps=args.fps,
            speed=args.speed,
            dpi=args.dpi,
            style=args.style,
            presentation=presentation,
        )

        if success:
            print(f"✓ Exported episode {args.episode_id} to {args.output}")
            return 0
        else:
            logger.error(f"✗ Failed to export episode {args.episode_id}")
            return 1

    else:
        # Batch export
        count = batch_export_videos(
            database_path=args.database,
            run_id=args.run_id,
            lane=args.lane,
            recordings_base_dir=args.recordings,
            output_dir=args.output_dir,
            stage=args.stage,
            reason=args.reason,
            min_reward=args.min_reward,
            max_reward=args.max_reward,
            limit=args.limit,
            fps=args.fps,
            speed=args.speed,
            dpi=args.dpi,
            style=args.style,
            presentation=presentation,
        )

        if not count:
            logger.error("No videos were exported")
            return 1
        print(f"✓ Exported {count} videos to {args.output_dir}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
