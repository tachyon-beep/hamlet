"""
Replay manager for episode playback.

Handles loading, decompressing, and streaming recorded episodes.
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import msgpack  # type: ignore[import-untyped]

from townlet.environment.reward_ledger import accumulate
from townlet.recording.codec import RecordingCodec
from townlet.recording.data_structures import (
    UnsupportedRecordingFormatError,
    deserialize_metadata,
    finite_recording_reward,
    require_recording_format,
    validate_recording_episode,
)
from townlet.recording.receipts import LEGACY_RECORDING_RUN

if TYPE_CHECKING:
    from townlet.demo.database import DemoDatabase

logger = logging.getLogger(__name__)


def _verified_recording_bytes(recording: dict[str, Any], recordings_root: Path) -> bytes:
    root = recordings_root.resolve(strict=True)
    locator = Path(recording["file_path"])
    if locator.is_absolute() or ".." in locator.parts:
        raise ValueError("Recording index requires a safe relative locator")
    path = (root / locator).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("Recording falls outside the selected recordings directory")
    data = path.read_bytes()
    if len(data) != recording["compressed_size_bytes"] or hashlib.sha256(data).hexdigest() != recording["file_sha256"]:
        raise ValueError("Recording bytes disagree with the published index")
    return data


class ReplayManager:
    """Manages replay of recorded episodes.

    Loads episode data from disk and provides step-by-step playback control.
    """

    def __init__(self, database: "DemoDatabase | Path", recordings_base_dir: Path, *, run_id: str, lane: int):
        """Initialize replay manager.

        Args:
            database: Database instance for querying recordings
            recordings_base_dir: Base directory for recording files
        """
        if not isinstance(run_id, str) or not run_id or type(lane) is not int or lane < 0:
            raise ValueError("Replay requires a run identity and a nonnegative lane")
        if run_id == LEGACY_RECORDING_RUN:
            raise ValueError("Replay cannot select a generation for the reserved run identity")
        self.run_id = run_id
        self.lane = lane
        self.database = database
        self.recordings_base_dir = Path(recordings_base_dir)
        if isinstance(database, Path):
            self.metrics_path = database
        else:
            self.metrics_path = database.db_path

        # Current replay state
        self.episode_id: int | None = None
        self.metadata: dict | None = None
        self.steps: list[dict] = []
        self.affordances: dict = {}
        self.current_step_index: int = 0
        self.playing: bool = False

    def _recording_rows(self, *, episode_id: int | None) -> list[dict[str, Any]]:
        if not isinstance(self.database, Path):
            if episode_id is not None:
                record = self.database.get_scoped_recording(run_id=self.run_id, episode_id=episode_id, lane=self.lane)
                return [] if record is None else [record]
            return self.database.list_scoped_recordings(run_id=self.run_id, lane=self.lane)

        from townlet.demo.database import read_scoped_recordings

        return [
            row
            for row in read_scoped_recordings(self.metrics_path, run_id=self.run_id, lane=self.lane)
            if episode_id is None or row["episode_id"] == episode_id
        ]

    def _read_payload(self, recording: dict[str, Any]) -> dict:
        encoded = _verified_recording_bytes(recording, self.recordings_base_dir)
        try:
            decoded = RecordingCodec(recording["codec"]).decode(encoded)
        except RuntimeError as exc:
            raise ValueError("Recording could not be decoded") from exc
        if len(decoded) != recording["file_size_bytes"]:
            raise ValueError("Recording size differs from its index")
        payload = require_recording_format(msgpack.unpackb(decoded, raw=False))
        metadata = payload.get("metadata")
        if not isinstance(metadata, dict) or any(metadata.get(key) != recording[key] for key in ("terminal_id", "terminal_outcome")):
            raise ValueError("Recording terminal identity differs from its index")
        return payload

    def read_episode(self, episode_id: int) -> dict | None:
        """Read without installing. Report format refusal separately from absent or invalid data."""
        try:
            rows = self._recording_rows(episode_id=episode_id)
            if not rows:
                logger.error("Recording not found: episode %s", episode_id)
                return None
            recording = rows[0]
            episode_data = self._read_payload(recording)
            validate_recording_episode(episode_data, expected_episode_id=episode_id)
            if episode_data["metadata"] != json.loads(recording["metadata_json"]) or len(episode_data["steps"]) != recording["frame_count"]:
                raise ValueError("Recording content differs from its published metadata")
            return dict(episode_data)
        except UnsupportedRecordingFormatError:
            raise
        except Exception as e:
            logger.error(f"Failed to load episode {episode_id}: {e}")
            return None

    def install(self, episode_id: int, episode_data: dict) -> None:
        """Install a candidate returned by read_episode for this episode."""
        self.episode_id = episode_id
        self.metadata = episode_data["metadata"]
        self.steps = episode_data["steps"]
        self.affordances = episode_data["affordances"]
        self.current_step_index = 0
        self.playing = False
        logger.info(
            f"Loaded episode {episode_id}: {len(self.steps)} steps, "
            f"survival={self.metadata['survival_steps']}, "
            f"reward={self.metadata['total_reward']:.1f}"
        )

    def load_episode(self, episode_id: int) -> bool:
        """Read, validate and install one episode; False (installing nothing) when it is absent or invalid."""
        try:
            episode_data = self.read_episode(episode_id)
        except UnsupportedRecordingFormatError as exc:
            logger.error("Failed to load episode %s: %s", episode_id, exc)
            return False
        if episode_data is None:
            return False
        self.install(episode_id, episode_data)
        return True

    def get_current_step(self) -> dict | None:
        """Get current step data.

        Returns:
            Step data dict or None if no episode loaded or at end
        """
        if not self.is_loaded():
            return None

        if self.current_step_index >= len(self.steps):
            return None

        return self.steps[self.current_step_index]

    def get_current_cumulative_reward(self) -> float:
        """Inclusive canonical prefix at the selected frame, independent of playback history."""
        if self.get_current_step() is None:
            raise ValueError("No selected replay frame")
        return inclusive_recording_reward_prefix(self.steps, self.current_step_index)

    def get_metadata(self) -> dict | None:
        """Get episode metadata.

        Returns:
            Metadata dict or None if no episode loaded
        """
        return self.metadata

    def get_affordances(self) -> dict:
        """Get affordance layout.

        Returns:
            Affordance layout dict {name: (x, y)}
        """
        return self.affordances

    def get_total_steps(self) -> int:
        """Get total number of steps in episode.

        Returns:
            Total steps, or 0 if no episode loaded
        """
        return len(self.steps) if self.is_loaded() else 0

    def get_current_step_index(self) -> int:
        """Get current step index.

        Returns:
            Current step index
        """
        return self.current_step_index

    def is_loaded(self) -> bool:
        """Check if an episode is loaded.

        Returns:
            True if episode is loaded
        """
        return self.episode_id is not None and len(self.steps) > 0

    def is_at_end(self) -> bool:
        """Check if replay is at the end.

        Returns:
            True if at end of episode
        """
        return self.current_step_index >= len(self.steps)

    def next_step(self) -> dict | None:
        """Advance to next step and return it.

        Returns:
            Next step data or None if at end
        """
        if not self.is_loaded() or self.is_at_end():
            return None

        self.current_step_index += 1
        return self.get_current_step()

    def seek(self, step_index: int) -> bool:
        """Seek to specific step index.

        Args:
            step_index: Target step index

        Returns:
            True if seek successful, False if out of bounds
        """
        if not self.is_loaded():
            return False

        if 0 <= step_index < len(self.steps):
            self.current_step_index = step_index
            return True

        return False

    def reset(self):
        """Reset replay to beginning."""
        self.current_step_index = 0
        self.playing = False

    def unload(self):
        """Unload current episode and clear state."""
        self.episode_id = None
        self.metadata = None
        self.steps = []
        self.affordances = {}
        self.current_step_index = 0
        self.playing = False

    def list_recordings(
        self,
        stage: int | None = None,
        reason: str | None = None,
        min_reward: float | None = None,
        max_reward: float | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Query available recordings from database.

        Args:
            stage: Filter by curriculum stage
            reason: Filter by recording reason
            min_reward: Filter by minimum total reward
            max_reward: Filter by maximum total reward
            limit: Maximum number of recordings to return

        Returns:
            List of recording metadata dicts
        """
        rows = self._recording_rows(episode_id=None)
        selected: list[dict[str, Any]] = []
        for row in sorted(rows, key=lambda item: item["episode_id"], reverse=True):
            if 0 <= limit <= len(selected):
                break
            if reason is not None and row["recording_reason"] != reason:
                continue
            if min_reward is not None and row["total_reward"] < min_reward:
                continue
            if max_reward is not None and row["total_reward"] > max_reward:
                continue
            payload = self._read_payload(row)
            metadata = json.loads(row["metadata_json"])
            if payload.get("metadata") != metadata:
                raise ValueError("Recording content differs from its published metadata")
            summary = deserialize_metadata(metadata)
            if stage is not None and summary.curriculum_stage != stage:
                continue
            selected.append({**metadata, **row})
        return selected


def inclusive_recording_reward_prefix(steps: list[dict], index: int) -> float:
    if type(index) is not int or not 0 <= index < len(steps):
        raise ValueError("No selected replay frame")
    return accumulate(finite_recording_reward(row["reward"]) for row in steps[: index + 1])
