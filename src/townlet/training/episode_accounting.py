"""Read and reconcile current offline episode accounting for curve exporters."""

from __future__ import annotations

import math
import sqlite3
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader  # type: ignore[import-untyped]
from tensorboard.compat.proto.event_pb2 import Event  # type: ignore[import-untyped]
from tensorboard.compat.proto.types_pb2 import DT_INT64  # type: ignore[import-untyped]
from tensorboard.plugins.scalar.metadata import PLUGIN_NAME as SCALAR_PLUGIN_NAME  # type: ignore[import-untyped]

from townlet.demo.database import read_existing_demo_snapshot, require_episode_completion_reason, require_owned_completion_reasons
from townlet.demo.run_identity import TrainingRun, read_training_run, training_event_directory
from townlet.training.checkpoint_utils import _DIGEST_LIMIT, load_checkpoint_for_mode
from townlet.training.load_modes import publications, run_directory
from townlet.training.tensorboard_segments import event_segment

_DURATION_SUFFIX = "/Episode/Live_Transitions"
_SLOT_ZERO = f"agent_0{_DURATION_SUFFIX}"
_INT64_TENSOR_FIELDS = {"dtype", "tensor_shape", "int64_val"}


def _read_lane_durations(event_dir: Path, episodes: set[int]) -> dict[str, dict[int, int]]:
    lane_values: dict[str, dict[int, int]] = {}
    # Read every original value. TensorBoard's chart accumulator can resample,
    # purge old steps, and retain only the first metadata attached to a tag.
    for path in sorted(event_dir.glob("events.out.tfevents.*")):
        event_segment(path)
        for record in RawEventFileLoader(str(path)).Load():
            event = Event.FromString(record)
            for sample in event.summary.value:
                if not sample.tag.endswith(_DURATION_SUFFIX):
                    continue
                key = f"{sample.tag}/{event.step}"
                if not sample.HasField("tensor") or sample.metadata.plugin_data.plugin_name != SCALAR_PLUGIN_NAME:
                    raise ValueError(f"Lane duration requires a canonical scalar-plugin tensor: {key}")
                tensor = sample.tensor
                if tensor.tensor_shape.unknown_rank or tensor.tensor_shape.dim:
                    raise ValueError(f"Lane duration requires a rank-zero tensor: {key}")
                fields = {field.name for field, _ in tensor.ListFields()}
                if tensor.dtype != DT_INT64 or len(tensor.int64_val) != 1 or fields - _INT64_TENSOR_FIELDS:
                    raise ValueError(f"Lane duration requires a scalar int64 payload: {key}")
                count = tensor.int64_val[0]
                if count <= 0:
                    raise ValueError(f"Lane duration must be a positive integer: {key}")
                if sample.tag not in lane_values:
                    lane_values[sample.tag] = {}
                readings = lane_values[sample.tag]
                if event.step in readings:
                    raise ValueError(f"Duplicate lane duration event: {key}")
                readings[event.step] = count

    if not (lane_values or episodes):
        return lane_values
    if _SLOT_ZERO not in lane_values:
        raise ValueError("Episode accounting requires explicit slot-zero duration events")
    for tag, readings in lane_values.items():
        if readings.keys() != episodes:
            raise ValueError(f"Missing or extra lane duration episodes: {tag}")
    return lane_values


@dataclass(frozen=True)
class EpisodeAccounting:
    episode_id: int
    live_transitions_agent0: int
    batch_episode_steps: int
    live_agent_transitions: int
    epsilon: float
    intrinsic_weight: float


def _file_signature(path: Path) -> tuple[int, ...]:
    info = path.lstat()
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _event_family(folder: Path) -> tuple[tuple[object, ...], ...]:
    if folder.resolve() != folder or not folder.is_dir():
        raise ValueError("Episode accounting requires a canonical TensorBoard duration events directory")
    records = []
    for path in [folder, *sorted(folder.glob("events.out.tfevents.*"))]:
        signature = _file_signature(path)
        if path != folder and not stat.S_ISREG(signature[2]):
            raise ValueError(f"Invalid TensorBoard event family member: {path}")
        records.append((path, *signature))
    return tuple(records)


def _read_episode_rows(connection: sqlite3.Connection, event_dir: Path) -> list[EpisodeAccounting]:
    values = connection.execute(
        "SELECT episode_id, live_transitions, batch_episode_steps, live_agent_transitions, epsilon, intrinsic_weight, completion_reason "
        "FROM episodes ORDER BY episode_id"
    )
    rows = []
    seen = set()
    for episode, duration, batch, live, epsilon, weight, reason in values:
        require_episode_completion_reason(reason)
        if any(type(value) is not int or value < 0 for value in (episode, duration, batch, live)):
            raise ValueError("Episode accounting units must be nonnegative integers")
        if episode in seen or not 0 < duration <= batch <= live:
            raise ValueError("Episode accounting has duplicate episodes or inconsistent lane/batch/live units")
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in (epsilon, weight)):
            raise ValueError("Episode exploration context must be finite")
        seen.add(episode)
        rows.append(EpisodeAccounting(episode, duration, batch, live, float(epsilon), float(weight)))
    require_owned_completion_reasons(connection, next_episode=None)
    lane_values = _read_lane_durations(event_dir, seen)
    for row in rows:
        duration_values = [readings[row.episode_id] for readings in lane_values.values()]
        if (
            lane_values[_SLOT_ZERO][row.episode_id] != row.live_transitions_agent0
            or sum(duration_values) != row.live_agent_transitions
            or max(duration_values) != row.batch_episode_steps
        ):
            raise ValueError(f"Database/TensorBoard episode accounting disagreement: {row.episode_id}")
    return rows


@contextmanager
def read_run_accounting(run_dir: Path) -> Iterator[tuple[TrainingRun, tuple[EpisodeAccounting, ...]]]:
    """Hold the stopped DB snapshot and verify that its event files stay unchanged."""
    db = run_dir.resolve() / "demo.db"
    run = read_training_run(db)
    with read_existing_demo_snapshot(db, exclusive_custody=True) as connection:
        events = training_event_directory(db, run_id=run.run_id)
        family = _event_family(events)
        rows = tuple(_read_episode_rows(connection, events))
        if not rows:
            raise ValueError("No completed episode accounting to export")
        yield run, rows
        if _event_family(events) != family or read_training_run(db) != run:
            raise ValueError("TensorBoard event family or run declaration changed during read")


def _checkpoint_count(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("completed_live_agent_steps must be a nonnegative integer")
    return value


@contextmanager
def verified_checkpoint_counters(
    run_dir: Path, run: TrainingRun, rows: tuple[EpisodeAccounting, ...]
) -> Iterator[tuple[tuple[int, int], ...]]:
    folder = run_directory(run_dir / "checkpoints", run.run_id)
    found = publications(folder)
    paths = tuple(found.values())
    checksums = tuple(path.with_suffix(".pt.sha256") for path in paths)
    if missing := next((path for path in checksums if not path.is_file()), None):
        raise FileNotFoundError(f"missing checkpoint checksum: {missing}. {_DIGEST_LIMIT}")
    members = {path: _file_signature(path) for path in (*paths, *checksums)}
    counters: list[tuple[int, int]] = []
    candidates = []
    for _, path in sorted(found.items()):
        state = load_checkpoint_for_mode(path, source_run_id=run.run_id, requested_mode="inference")
        candidates.append((state["checkpoint_boundary"]["next_episode"], _checkpoint_count(state["completed_live_agent_steps"])))
    observed, ordinal = 0, 0
    for boundary, count in candidates:
        if counters and (boundary < counters[-1][0] or count < counters[-1][1]):
            raise ValueError("completed_live_agent_steps must be monotone in episode order")
        if counters and boundary == counters[-1][0]:
            if count != counters[-1][1]:
                raise ValueError("publications at the same boundary disagree on completed transitions")
            continue
        while ordinal < len(rows) and rows[ordinal].episode_id < boundary:
            if rows[ordinal].episode_id != ordinal:
                raise ValueError(f"{run_dir}: missing SQL episode {ordinal} before checkpoint at {boundary}")
            observed += rows[ordinal].live_agent_transitions
            ordinal += 1
        if ordinal != boundary or count != observed:
            raise ValueError(f"{run_dir}: checkpoint/episode live-agent transition accounting disagreement")
        counters.append((boundary, count))
    yield tuple(counters)
    if any(_file_signature(path) != signature for path, signature in members.items()) or publications(folder) != found:
        raise ValueError("Checkpoint files changed during read")
