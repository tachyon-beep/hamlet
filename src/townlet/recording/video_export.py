"""
Video export for episode replay.

Exports recorded episodes to MP4 video files suitable for YouTube.
Uses EpisodeVideoRenderer for frame generation and ffmpeg for encoding.
"""

import logging
import math
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

from townlet.config.presentation_config import PresentationConfig
from townlet.recording.replay import ReplayManager
from townlet.recording.video_renderer import EpisodeVideoRenderer

logger = logging.getLogger(__name__)


def playback_frame_rate(fps: int, speed: float) -> Fraction:
    """The exact encoded frame rate: ``fps`` frames per second played ``speed`` times faster.

    Both must be positive and finite; the rate is never truncated, so a slow-motion export
    keeps its declared rate instead of collapsing to zero.
    """
    if type(fps) is not int or fps <= 0:
        raise ValueError(f"fps must be a positive integer, got {fps!r}")
    if type(speed) not in (int, float) or not math.isfinite(speed) or speed <= 0:
        raise ValueError(f"speed must be a positive finite number, got {speed!r}")
    return Fraction(fps) * Fraction(str(float(speed)))


def ffmpeg_available() -> bool:
    """Whether an ``ffmpeg`` executable answers ``-version``. Checked before any frame is rendered."""
    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    except subprocess.CalledProcessError, FileNotFoundError:
        logger.error("ffmpeg not found. Please install ffmpeg.")
        return False
    return True


def _report_unrecorded_lane(database_path: Path, *, run_id: str, lane: int) -> None:
    """Name the run's recorded lanes when the requested one recorded nothing.

    A run records one world, declared by ``run.envelope.recording.lane``; asking for another lane
    finds nothing, and the refusal says which lanes do hold recordings.
    """
    from townlet.demo.database import read_scoped_recordings

    try:
        recorded = sorted({row["lane"] for row in read_scoped_recordings(Path(database_path), run_id=run_id, lane=None)})
    except OSError, ValueError:
        return  # The reader's own refusal has been reported.
    if lane not in recorded:
        logger.error(
            "Run %r recorded no episodes of lane %d; it recorded lanes %s. A run records only the world declared "
            "by run.envelope.recording.lane.",
            run_id,
            lane,
            recorded,
        )


def export_episode_video(
    episode_id: int,
    database_path: Path | str,
    recordings_base_dir: Path | str,
    output_path: Path | str,
    fps: int = 30,
    speed: float = 1.0,
    dpi: int = 100,
    style: str = "dark",
    *,
    run_id: str,
    lane: int,
    presentation: PresentationConfig | None,
) -> bool:
    """Export episode to MP4 video.

    Args:
        episode_id: Episode ID to export
        database_path: Path to demo database
        recordings_base_dir: Base directory for recordings
        output_path: Output MP4 file path
        fps: Frames per second (default 30)
        speed: Playback speed multiplier (default 1.0)
        dpi: Dots per inch for rendering (default 100 = 1600×900)
        style: Visual style ("dark" or "light")
        presentation: The pack's declared presentation (``CompiledUniverse.presentation``), or None to
            draw every affordance and meter in one neutral style. A recording holds no presentation.

    Returns:
        True if export succeeded, False otherwise

    Raises:
        ValueError: ``fps`` or ``speed`` is not positive and finite (checked before any work).
    """
    playback_frame_rate(fps, speed)
    if not ffmpeg_available():
        return False
    replay = ReplayManager(Path(database_path), Path(recordings_base_dir), run_id=run_id, lane=lane)
    exported = _export_replay(replay, episode_id, Path(output_path), fps=fps, speed=speed, dpi=dpi, style=style, presentation=presentation)
    if not exported:
        _report_unrecorded_lane(Path(database_path), run_id=run_id, lane=lane)
    return exported


def _export_replay(
    replay: ReplayManager,
    episode_id: int,
    output_path: Path,
    *,
    fps: int,
    speed: float,
    dpi: int,
    style: str,
    presentation: PresentationConfig | None,
) -> bool:
    logger.info("Loading episode %s...", episode_id)
    if not replay.load_episode(episode_id):
        logger.error("Failed to load episode %s", episode_id)
        return False

    # Initialize renderer
    metadata = replay.get_metadata()
    affordances = replay.get_affordances()
    total_steps = replay.get_total_steps()

    if metadata is None:
        logger.error("Failed to get episode metadata")
        return False

    substrate = metadata["substrate"]
    if substrate["kind"] != "grid" or substrate["rank"] != 2:
        logger.error("Video export draws 2-D grid recordings; episode %s has substrate %s", episode_id, substrate)
        return False

    logger.info(f"Rendering {total_steps} frames at {dpi} DPI (stage {metadata['curriculum_stage']})...")

    width, height = substrate["sizes"]
    renderer = EpisodeVideoRenderer(width=width, height=height, presentation=presentation, dpi=dpi, style=style)

    # Render frames to temporary directory
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        frame_paths = []

        for step_index in range(total_steps):
            replay.seek(step_index)
            step_data = replay.get_current_step()

            if step_data is None:
                logger.error(f"Failed to get step data at index {step_index}")
                return False

            # Render frame
            frame = renderer.render_frame(step_data, metadata, affordances)

            # Save frame as PNG
            frame_path = tmpdir_path / f"frame_{step_index:06d}.png"
            frame_paths.append(frame_path)

            # Write frame (using PIL for simplicity)
            from PIL import Image

            img = Image.fromarray(frame)
            img.save(frame_path)

        logger.info(f"Rendered {len(frame_paths)} frames")

        # Encode with ffmpeg
        logger.info(f"Encoding to MP4 at {fps} FPS...")
        success = _encode_video_ffmpeg(tmpdir_path, output_path, fps=fps, speed=speed)

        if success:
            file_size_mb = output_path.stat().st_size / (1024 * 1024)
            logger.info(f"Video exported to {output_path} ({file_size_mb:.1f} MB)")
            return True
        else:
            logger.error("Video encoding failed")
            return False


def _encode_video_ffmpeg(frames_dir: Path, output_path: Path, *, fps: int, speed: float) -> bool:
    """Encode frames to MP4 using ffmpeg; callers check ``ffmpeg_available()`` before rendering.

    Args:
        frames_dir: Directory containing frame_*.png files
        output_path: Output MP4 path
        fps: Frames per second
        speed: Playback speed multiplier

    Returns:
        True if encoding succeeded
    """
    rate = playback_frame_rate(fps, speed)
    effective_fps = str(rate.numerator) if rate.denominator == 1 else f"{rate.numerator}/{rate.denominator}"

    # Build ffmpeg command
    # Use h264 codec with high quality settings suitable for YouTube
    cmd = [
        "ffmpeg",
        "-y",  # Overwrite output file
        "-framerate",
        effective_fps,
        "-pattern_type",
        "glob",
        "-i",
        str(frames_dir / "frame_*.png"),
        "-c:v",
        "libx264",  # H.264 codec
        "-pix_fmt",
        "yuv420p",  # YouTube-compatible pixel format
        "-crf",
        "18",  # High quality (0=lossless, 23=default, 51=worst)
        "-preset",
        "slow",  # Better compression
        str(output_path),
    ]

    try:
        subprocess.run(cmd, capture_output=True, check=True, text=True)
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"ffmpeg encoding failed: {e.stderr}")
        return False


def batch_export_videos(
    database_path: Path | str,
    recordings_base_dir: Path | str,
    output_dir: Path | str,
    stage: int | None = None,
    reason: str | None = None,
    min_reward: float | None = None,
    max_reward: float | None = None,
    limit: int = 100,
    fps: int = 30,
    speed: float = 1.0,
    dpi: int = 100,
    style: str = "dark",
    *,
    run_id: str,
    lane: int,
    presentation: PresentationConfig | None,
) -> int:
    """Batch export multiple episodes to MP4.

    Args:
        database_path: Path to demo database
        recordings_base_dir: Base directory for recordings
        output_dir: Output directory for MP4 files
        stage: Filter by curriculum stage (optional)
        reason: Filter by recording reason (optional)
        min_reward: Minimum reward threshold (optional)
        max_reward: Maximum reward threshold (optional)
        limit: Maximum number of videos to export
        fps: Frames per second
        speed: Playback speed multiplier
        dpi: Dots per inch for rendering
        style: Visual style
        presentation: The pack's declared presentation, as for ``export_episode_video``

    Returns:
        Number of successfully exported videos

    Raises:
        ValueError: ``fps`` or ``speed`` is not positive and finite (checked before any work).
    """
    playback_frame_rate(fps, speed)
    if not ffmpeg_available():
        return 0
    replay = ReplayManager(Path(database_path), Path(recordings_base_dir), run_id=run_id, lane=lane)
    output_dir = Path(output_dir)
    try:
        recordings = replay.list_recordings(stage=stage, reason=reason, min_reward=min_reward, max_reward=max_reward, limit=limit)
    except (OSError, ValueError) as exc:
        logger.error("Could not list recordings for video export: %s", exc)
        return 0
    if not recordings:
        _report_unrecorded_lane(Path(database_path), run_id=run_id, lane=lane)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Found %s episodes to export", len(recordings))
    success_count = 0
    for recording in recordings:
        episode = recording["episode_id"]
        output = output_dir / f"episode_{episode:06d}.mp4"
        if _export_replay(replay, episode, output, fps=fps, speed=speed, dpi=dpi, style=style, presentation=presentation):
            success_count += 1
    logger.info("Exported %s/%s videos", success_count, len(recordings))
    return success_count
