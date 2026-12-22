"""TensorBoard logging for Hamlet training metrics.

Provides structured logging of training metrics to TensorBoard with
support for scalar metrics, histograms, and custom visualizations.

Integration:
    - Designed to work alongside existing DemoDatabase
    - Automatic flush every N episodes
    - BAC telemetry arrives as one scalar set per batch episode (see ``training/telemetry.py``)
"""

import json
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, get_args

from tensorboard.compat.proto.summary_pb2 import Summary  # type: ignore[import-untyped]
from tensorboard.compat.proto.tensor_pb2 import TensorProto  # type: ignore[import-untyped]
from tensorboard.compat.proto.types_pb2 import DT_DOUBLE, DT_INT64  # type: ignore[import-untyped]
from tensorboard.plugins.scalar.metadata import create_summary_metadata  # type: ignore[import-untyped]
from torch.utils.tensorboard import SummaryWriter
from torch.utils.tensorboard.summary import hparams as hparams_summaries

from townlet.config.terminals_config import TERMINAL_ID_PATTERN
from townlet.environment.reward_ledger import require_composition
from townlet.population.runtime_registry import OwnedSinkBatch, TrainingStatus
from townlet.training.episode import CompletionReason
from townlet.training.telemetry import EpisodeScalars
from townlet.training.tensorboard_segments import event_segment_suffix

_TENSORBOARD_MAX_STEP = (1 << 63) - 1


def _owned_event_step(step: int) -> None:
    if type(step) is not int or not 0 <= step <= _TENSORBOARD_MAX_STEP:
        raise ValueError("TensorBoard event step must be a nonnegative signed 64-bit integer")


def _finite_episode_metric(value: object, field: str) -> float:
    """Accept finite numeric episode fields without coercing strings or booleans."""
    if type(value) not in (int, float):
        raise ValueError(f"Episode {field} must be numeric and not bool")
    try:
        result = float(value)  # type: ignore[arg-type]
    except OverflowError as error:
        raise ValueError(f"Episode {field} must be finite") from error
    if not math.isfinite(result):
        raise ValueError(f"Episode {field} must be finite")
    return result


def _episode_count(value: object, field: str, minimum: int) -> int:
    """Require exact integer counts before publishing a completed episode."""
    if type(value) is not int or value < minimum:
        raise ValueError(f"Episode {field} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True, slots=True, kw_only=True)
class OwnedEpisodeDisplay:
    """Episode-bound exploration and curriculum readings from the runner."""

    agent_id: str
    curriculum_stage: int
    epsilon: float
    intrinsic_weight: float


def _agent_prefix(agent_id: str) -> str:
    if not isinstance(agent_id, str) or not agent_id.strip():
        raise ValueError("agent_id must be a nonempty string")
    return f"{agent_id}/"


class _EpisodeEvents:
    """The one point events reach the event file: an open episode's events wait for its commit."""

    def __init__(self, sink: Any) -> None:
        self._sink = sink
        self.pending: list[Any] | None = None

    def add_event(self, event: Any) -> None:
        if self.pending is None:
            self._sink.add_event(event)
        else:
            self.pending.append(event)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sink, name)


class TensorBoardLogger:
    """Logs Hamlet training metrics to TensorBoard.

    Between ``begin_episode`` and ``commit_episode`` every event is held in memory, so an
    episode that is discarded, or cut by a kill, leaves nothing in the event files.

    Tracks per-episode metrics for survival and rewards, exploration, curriculum progression,
    the agent state roster, and the BAC telemetry of each batch episode (learner, replay, curiosity,
    drive terms and brain).
    """

    def __init__(self, log_dir: Path | str, *, flush_every: int, segment: int):
        """Initialize TensorBoard logger.

        Args:
            log_dir: Directory for TensorBoard logs (e.g., "runs/exp_name")
            flush_every: Flush to disk every N episode logs
            segment: Sequence of the checkpoint before this event file (zero for the initial segment).
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        _owned_event_step(segment)
        self.writer = SummaryWriter(str(self.log_dir), filename_suffix=event_segment_suffix(segment))
        self._attach_episode_buffer()
        if type(flush_every) is not int or flush_every < 1:
            raise ValueError("flush_every must be a positive integer")
        self.flush_every = flush_every
        self.episodes_logged = 0

    def _attach_episode_buffer(self) -> None:
        file_writer = self.writer._get_file_writer()
        self._events = _EpisodeEvents(file_writer.event_writer)
        file_writer.event_writer = self._events
        self._segment_open = True

    def close_segment(self) -> None:
        """Flush and close the event file at a committed episode boundary."""
        if self.episode_open:
            raise RuntimeError("Cannot close a TensorBoard segment inside an open episode")
        if self._segment_open:
            self.writer.flush()
            self.writer.close()
            self._segment_open = False

    def begin_segment(self, sequence: int) -> None:
        """Start the segment that follows the checkpoint at this sequence."""
        _owned_event_step(sequence)
        if self._segment_open:
            raise RuntimeError("Close the current TensorBoard segment before starting another")
        self.writer.filename_suffix = f".seg{sequence:05d}"
        self._attach_episode_buffer()

    @property
    def segment_open(self) -> bool:
        return self._segment_open

    @property
    def episode_open(self) -> bool:
        return self._events.pending is not None

    def begin_episode(self) -> None:
        """Hold every event from here until the episode commits or is discarded."""
        if not self._segment_open:
            raise RuntimeError("Cannot begin an episode without a TensorBoard segment")
        if self._events.pending is not None:
            raise RuntimeError("TensorBoard episode is already open")
        self._events.pending = []

    def commit_episode(self) -> None:
        """Write the open episode's events in the order they were emitted."""
        pending = self._events.pending
        if pending is None:
            raise RuntimeError("TensorBoard has no open episode to commit")
        self._events.pending = None
        for event in pending:
            self._events.add_event(event)

    def discard_episode(self) -> None:
        """Drop the open episode's events; the episode was never committed."""
        if self._events.pending is None:
            raise RuntimeError("TensorBoard has no open episode to discard")
        self._events.pending = None

    def _write_exact_scalars(self, step: int, scalars: Mapping[str, int | float]) -> None:
        """Write scalar-plugin tensors with their numeric types preserved."""
        _owned_event_step(step)
        summaries = []
        for tag, value in scalars.items():
            if isinstance(value, int):
                # Counts beyond TensorProto's range stay in the canonical receipt.
                if not 0 <= value <= _TENSORBOARD_MAX_STEP:
                    continue
                tensor = TensorProto(dtype=DT_INT64, int64_val=[value])
            else:
                tensor = TensorProto(dtype=DT_DOUBLE, double_val=[value])
            summaries.append(Summary.Value(tag=tag, metadata=create_summary_metadata(display_name="", description=""), tensor=tensor))
        self.writer._get_file_writer().add_summary(Summary(value=summaries), step)

    def log_episode(
        self,
        episode: int,
        live_transitions: int,
        total_reward: float,
        extrinsic_reward: float,
        intrinsic_reward: float,
        shaping_reward: float,
        adjustment_reward: float,
        composition_reward: float,
        curriculum_stage: int,
        epsilon: float,
        intrinsic_weight: float,
        agent_id: str,
    ):
        """Log per-episode metrics.

        Args:
            episode: Episode number (x-axis)
            live_transitions: Live transitions
            total_reward: Combined reward
            extrinsic_reward: Environment reward (DAC extrinsic component)
            intrinsic_reward: RND novelty reward (DAC intrinsic component)
            shaping_reward: Behavioral incentive reward (DAC shaping component)
            adjustment_reward: Delivery adjustment
            composition_reward: Floating rounding
            curriculum_stage: Curriculum stage the episode was played at
            epsilon: Exploration rate
            intrinsic_weight: Intrinsic motivation weight
            agent_id: Agent identifier
        """
        prefix = _agent_prefix(agent_id)

        scalars: dict[str, int | float] = {
            "Episode/Live_Transitions": _episode_count(live_transitions, "live_transitions", 0),
            "Episode/Total_Reward": _finite_episode_metric(total_reward, "total_reward"),
            "Episode/Extrinsic_Reward": _finite_episode_metric(extrinsic_reward, "extrinsic_reward"),
            "Episode/Intrinsic_Reward": _finite_episode_metric(intrinsic_reward, "intrinsic_reward"),
            "Episode/Shaping_Reward": _finite_episode_metric(shaping_reward, "shaping_reward"),
            "Episode/Adjustment_Reward": _finite_episode_metric(adjustment_reward, "adjustment_reward"),
            "Episode/Composition_Reward": _finite_episode_metric(composition_reward, "composition_reward"),
            "Curriculum/Stage": _episode_count(curriculum_stage, "curriculum_stage", 0),
            "Exploration/Epsilon": _finite_episode_metric(epsilon, "epsilon"),
            "Exploration/Intrinsic_Weight": _finite_episode_metric(intrinsic_weight, "intrinsic_weight"),
        }
        require_composition(
            scalars["Episode/Total_Reward"],
            scalars["Episode/Extrinsic_Reward"],
            scalars["Episode/Intrinsic_Reward"],
            scalars["Episode/Shaping_Reward"],
            scalars["Episode/Adjustment_Reward"],
            scalars["Episode/Composition_Reward"],
        )
        if total_reward != 0:
            scalars["Episode/Intrinsic_Ratio"] = _finite_episode_metric(intrinsic_reward / total_reward, "intrinsic_ratio")
        self._write_exact_scalars(episode, {prefix + tag: value for tag, value in scalars.items()})

        self.episodes_logged += 1

        # Auto-flush
        if self.episodes_logged % self.flush_every == 0:
            self.writer.flush()

    def log_multi_agent_episode(self, episode: int, agents: list[dict[str, Any]]) -> None:
        """Validate the complete canonical batch before publishing any agent outcome.

        MED-19: Flush counter increments per agent, not per episode. This means flush
        happens every N agent logs (e.g., 10 agents × 1 episode = flush every episode
        if flush_every=10). This is intentional - allows finer flush granularity in
        multi-agent scenarios.
        """
        _episode_count(episode, "episode", 0)
        prepared: list[tuple[dict[str, Any], str]] = []
        required_fields = (
            "agent_id",
            "live_transitions",
            "total_reward",
            "extrinsic_reward",
            "intrinsic_reward",
            "shaping_reward",
            "adjustment_reward",
            "composition_reward",
            "completion_reason",
            "curriculum_stage",
            "epsilon",
            "intrinsic_weight",
        )
        for data in agents:
            if not isinstance(data, dict):
                raise ValueError("Episode agent metrics must be a dictionary")
            for field in required_fields:
                if field not in data:
                    raise ValueError(f"Episode missing required {field}")
            agent_identifier = data["agent_id"]
            if not isinstance(agent_identifier, str) or not agent_identifier.strip():
                raise ValueError("Episode agent_id must be a nonempty string")
            reason = data["completion_reason"]
            if type(reason) is not str or reason not in get_args(CompletionReason):
                raise ValueError("Episode completion_reason is outside the shared vocabulary")
            metrics: dict[str, Any] = {
                "agent_id": agent_identifier,
                "live_transitions": _episode_count(data["live_transitions"], "live_transitions", 1),
                "total_reward": _finite_episode_metric(data["total_reward"], "total_reward"),
                "extrinsic_reward": _finite_episode_metric(data["extrinsic_reward"], "extrinsic_reward"),
                "intrinsic_reward": _finite_episode_metric(data["intrinsic_reward"], "intrinsic_reward"),
                "shaping_reward": _finite_episode_metric(data["shaping_reward"], "shaping_reward"),
                "adjustment_reward": _finite_episode_metric(data["adjustment_reward"], "adjustment_reward"),
                "composition_reward": _finite_episode_metric(data["composition_reward"], "composition_reward"),
                "curriculum_stage": _episode_count(data["curriculum_stage"], "curriculum_stage", 0),
                "epsilon": _finite_episode_metric(data["epsilon"], "epsilon"),
                "intrinsic_weight": _finite_episode_metric(data["intrinsic_weight"], "intrinsic_weight"),
            }
            require_composition(
                metrics["total_reward"],
                metrics["extrinsic_reward"],
                metrics["intrinsic_reward"],
                metrics["shaping_reward"],
                metrics["adjustment_reward"],
                metrics["composition_reward"],
            )
            if metrics["total_reward"] != 0 and not math.isfinite(metrics["intrinsic_reward"] / metrics["total_reward"]):
                raise ValueError("Episode intrinsic reward ratio must be finite")
            prepared.append((metrics, reason))
        for metrics, reason in prepared:
            self.log_episode(episode=episode, **metrics)
            self.writer.add_text(f"{metrics['agent_id']}/Episode/Completion_Reason", reason, episode)

    def log_owned_batch(self, batch: OwnedSinkBatch, *, episode_metrics: tuple[OwnedEpisodeDisplay, ...] | None) -> None:
        """Write owned receipts and project charts for eligible public episodes."""
        _owned_event_step(batch.batch_episode)
        if batch.td_optimizer_update is not None:
            _owned_event_step(batch.td_optimizer_update)
        payload = batch.to_payload()
        receipt = json.dumps(payload, sort_keys=True, allow_nan=False)
        if episode_metrics is not None:
            if tuple(display.agent_id for display in episode_metrics) != tuple(lane.agent_id for lane in batch.lanes):
                raise ValueError("Episode display agent IDs disagree with owned lane order")
            display_rows = [{**lane, **asdict(display)} for lane, display in zip(payload["lanes"], episode_metrics, strict=True)]
            self.log_multi_agent_episode(batch.batch_episode, display_rows)
            for lane in batch.lanes:
                if lane.terminal_id is not None:
                    self.writer.add_text(f"{lane.agent_id}/Episode/Terminal", lane.terminal_id, batch.batch_episode)
            self._write_exact_scalars(
                batch.batch_episode,
                {"Batch/Vector_Ticks": batch.clocks.vector_ticks, "Batch/Live_Agent_Transitions": batch.clocks.eligible_transitions},
            )
        if batch.measurements is not None:
            values = {f"Measures/{row.name}": row.value for row in batch.measurements.readings if row.value is not None}
            if values:
                self._write_exact_scalars(batch.batch_episode, values)
        self.writer.add_text("Owned/Batch", receipt, batch.batch_episode)
        counts = {**payload["clocks"], "native_completions": payload["native_completions"]}
        self._write_exact_scalars(batch.batch_episode, {f"Owned/{unit}": count for unit, count in counts.items()})
        if batch.mean_absolute_td_error is not None:
            self.writer.add_scalar(
                "Owned/mean_absolute_td_error",
                batch.mean_absolute_td_error,
                batch.td_optimizer_update,
                new_style=True,
                double_precision=True,
            )

    def log_owned_terminal(self, *, status: TrainingStatus, batch_episode: int) -> None:
        """Publish the run terminal status separately from immutable lane endings."""
        _owned_event_step(batch_episode)
        if type(status) is not str or status not in get_args(TrainingStatus):
            raise ValueError("Unknown terminal training status")
        self.writer.add_text("Owned/Terminal_Status", status, batch_episode)

    def log_curriculum_transitions(self, episode: int, events: list[dict[str, Any]]) -> None:
        """Publish each completed world's transition at its actual batch episode."""
        _owned_event_step(episode)
        rows: list[tuple[str, dict[str, int | float], str]] = []
        for event in events:
            world = event["world_id"]
            if not isinstance(world, str) or not world.strip():
                raise ValueError("Curriculum transition requires a world_id")
            try:
                world.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError("Curriculum transition world_id must encode as UTF-8") from exc
            if _episode_count(event["batch_episode"], "batch_episode", 0) != episode:
                raise ValueError("Curriculum transition batch_episode disagrees with the completed batch")
            lane = _episode_count(event["agent_idx"], "agent_idx", 0)
            sequence = _episode_count(event["world_episode_seq"], "world_episode_seq", 0)
            previous = _episode_count(event["from_stage"], "from_stage", 1)
            stage = _episode_count(event["to_stage"], "to_stage", 1)
            dwell = _episode_count(event["steps_at_stage"], "steps_at_stage", 0)
            name, better = event["measure_name"], event["measure_better"]
            if not isinstance(name, str) or re.fullmatch(TERMINAL_ID_PATTERN, name) is None:
                raise ValueError("Curriculum transition requires a valid measure_name")
            if better not in ("higher", "lower"):
                raise ValueError("Curriculum transition measure_better must be higher or lower")
            score = _finite_episode_metric(event["measure_value"], "measure_value")
            progress = _finite_episode_metric(event["learning_progress"], "learning_progress")
            entropy = _finite_episode_metric(event["entropy"], "entropy")
            reason = event["reason"]
            if reason not in ("advance", "retreat"):
                raise ValueError("Unknown curriculum transition reason")
            metrics: dict[str, int | float] = {"Stage": stage, f"Measures/{name}": score, "Learning_Progress": progress, "Entropy": entropy}
            summary = (
                f"{reason.upper()} {previous}→{stage} | {name}={score:.6g} ({better} is better), learning={progress:.3f}, "
                f"entropy={entropy:.3f}, steps_at_stage={dwell}, lane={lane}, world_episode_seq={sequence}"
            )
            rows.append((f"{world}/Curriculum/", metrics, summary))

        for prefix, metrics, summary in rows:
            self._write_exact_scalars(episode, {prefix + label: value for label, value in metrics.items()})
            if hasattr(self.writer, "add_text"):
                self.writer.add_text(prefix + "Transition", summary, episode)

    def log_episode_telemetry(self, *, scalars: EpisodeScalars, episode: int, optimizer_updates: int, predictor_minibatches: int) -> None:
        """Publish one batch episode's BAC telemetry, each family on its own step axis.

        ``Learner/*`` and ``Brain/*`` sit on the cumulative optimizer-update clock, and
        ``Curiosity/Predictor_*`` on the cumulative predictor-minibatch clock; each is present only
        when its clock advanced during the episode, so both axes stay strictly increasing. Every
        other tag sits on the batch episode.

        These are diagnostics, not a ledger: a non-finite reading (an infinite float32 loss, say)
        is published as it is, never refused, so telemetry cannot fail a run that training
        survives. Only a value that is not a number, or a bad step, refuses, before any write.
        """
        axes = (
            (optimizer_updates, scalars.by_update_clock),
            (predictor_minibatches, scalars.by_predictor_clock),
            (episode, scalars.by_episode),
        )
        for step, values in axes:
            if values:
                _owned_event_step(step)
            for tag, value in values.items():
                if type(value) not in (int, float):
                    raise ValueError(f"Telemetry {tag} must be an int or float")
        for step, values in axes:
            if values:
                self._write_exact_scalars(step, values)

    def log_state(
        self,
        episode: int,
        step: int,
        state: dict[str, float],
        agent_id: str,
    ):
        """Log the agent state roster (each stored agent scalar, in declaration order).

        Args:
            episode: Current episode
            step: Step within episode
            state: Dict of variable id -> value
            agent_id: Agent identifier
        """
        prefix = _agent_prefix(agent_id)

        # HIGH-06: Use larger multiplier (10000) to prevent collision when episodes > 1000 steps
        # L3 config has 1440-step episodes, so 1000 multiplier causes non-monotonic x-axis
        global_step = episode * 10000 + step

        for name, value in state.items():
            self.writer.add_scalar(f"{prefix}State/{name}", value, global_step)

    def log_affordance_usage(
        self,
        episode: int,
        affordance_counts: dict[str, int],
        agent_id: str,
    ):
        """Log effort: the successful interaction ticks at each affordance.

        Completions and interruptions are separate facts, published with the episode telemetry.

        Args:
            episode: Current episode
            affordance_counts: Dict of affordance_name -> successful ticks
            agent_id: Agent identifier
        """
        prefix = _agent_prefix(agent_id)

        for affordance, count in affordance_counts.items():
            self.writer.add_scalar(f"{prefix}Affordances/{affordance}", count, episode)

    def log_custom_action_usage(
        self,
        episode: int,
        action_counts: dict[str, int],
        agent_id: str,
    ):
        """Log custom action usage statistics (REST, MEDITATE, etc.).

        Args:
            episode: Current episode
            action_counts: Dict of action_name -> use_count
            agent_id: Agent identifier
        """
        prefix = _agent_prefix(agent_id)

        for action, count in action_counts.items():
            self.writer.add_scalar(f"{prefix}CustomActions/{action}", count, episode)

    def log_in_stream_hparams(self, *, hparams: dict[str, Any], metrics: dict[str, float], step: int) -> None:
        """Publish HParams and their metrics in the current boundary's segment."""
        if self.episode_open or not self._segment_open:
            raise RuntimeError("Hyperparameters require an open segment at an episode boundary")
        _owned_event_step(step)
        file_writer = self.writer._get_file_writer()
        for summary in hparams_summaries(hparams, metrics):
            file_writer.add_summary(summary, step)
        for tag, value in metrics.items():
            self.writer.add_scalar(tag, value, step)

    def flush(self):
        """Force flush all pending writes to disk."""
        self.writer.flush()

    def close(self):
        """Close writer and flush all committed writes; an open episode's events are dropped."""
        self._events.pending = None
        self.close_segment()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit (auto-close)."""
        self.close()
