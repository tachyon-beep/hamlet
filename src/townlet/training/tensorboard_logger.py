"""TensorBoard logging for Hamlet training metrics.

Provides structured logging of training metrics to TensorBoard with
support for scalar metrics, histograms, and custom visualizations.

Integration:
    - Designed to work alongside existing DemoDatabase
    - Minimal overhead (~1ms per log call)
    - Automatic flush every N episodes
    - Safe for multi-agent scenarios
"""

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, get_args

import torch
from tensorboard.compat.proto.summary_pb2 import Summary  # type: ignore[import-untyped]
from tensorboard.compat.proto.tensor_pb2 import TensorProto  # type: ignore[import-untyped]
from tensorboard.compat.proto.types_pb2 import DT_DOUBLE, DT_INT64  # type: ignore[import-untyped]
from tensorboard.plugins.scalar.metadata import create_summary_metadata  # type: ignore[import-untyped]
from torch.utils.tensorboard import SummaryWriter
from torch.utils.tensorboard.summary import hparams as hparams_summaries

from townlet.environment.reward_ledger import require_composition
from townlet.population.runtime_registry import OwnedSinkBatch, TrainingStatus
from townlet.training.episode import CompletionReason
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

    Tracks per-episode and per-step metrics for:
    - Survival time and rewards
    - Learning progress (Q-values, TD error, losses)
    - Exploration metrics (epsilon, intrinsic weight, RND errors)
    - Curriculum progression
    - Meter dynamics (agent health, resource management)
    - Network gradients and weights

    Example:
        >>> logger = TensorBoardLogger(log_dir="runs/experiment_1", segment=0)
        >>> logger.log_episode(
        ...     episode=100,
        ...     survival_time=250,
        ...     total_reward=42.5,
        ...     extrinsic_reward=40.0,
        ...     intrinsic_reward=2.5,
        ...     shaping_reward=0.0,
        ...     composition_reward=0.0,
        ...     curriculum_stage=3
        ... )
        >>> logger.log_training_step(
        ...     step=1000,
        ...     td_error=0.5,
        ...     q_values=torch.tensor([1.0, 2.0, 3.0])
        ... )
        >>> logger.close()
    """

    def __init__(
        self,
        log_dir: Path | str,
        flush_every: int = 10,
        log_gradients: bool = False,
        log_histograms: bool = True,
        *,
        segment: int,
    ):
        """Initialize TensorBoard logger.

        Args:
            log_dir: Directory for TensorBoard logs (e.g., "runs/exp_name")
            segment: Sequence of the checkpoint before this event file (zero for the initial segment).
            flush_every: Flush to disk every N episodes (default: 10)
            log_gradients: Log gradient norms (can be expensive)
            log_histograms: Log weight/activation distributions
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        _owned_event_step(segment)
        self.writer = SummaryWriter(str(self.log_dir), filename_suffix=event_segment_suffix(segment))
        self._attach_episode_buffer()
        self.flush_every = flush_every
        self.log_gradients = log_gradients
        self.log_histograms = log_histograms

        # Track last flush
        self.last_flush_episode = 0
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
        survival_time: int,
        total_reward: float,
        extrinsic_reward: float,
        intrinsic_reward: float,
        shaping_reward: float,
        composition_reward: float,
        curriculum_stage: int = 1,
        epsilon: float = 0.0,
        intrinsic_weight: float = 0.0,
        agent_id: str = "agent_0",
    ):
        """Log per-episode metrics.

        Args:
            episode: Episode number (x-axis)
            survival_time: Steps survived
            total_reward: Combined reward
            extrinsic_reward: Environment reward (DAC extrinsic component)
            intrinsic_reward: RND novelty reward (DAC intrinsic component)
            shaping_reward: Behavioral incentive reward (DAC shaping component)
            composition_reward: What normalize and clip changed (total minus the other components)
            curriculum_stage: Curriculum stage the episode was played at
            epsilon: Exploration rate
            intrinsic_weight: Intrinsic motivation weight
            agent_id: Agent identifier for multi-agent scenarios (defaults to "agent_0" if empty)
        """
        # LOW-08: Provide default for empty agent_id to prevent malformed metric paths
        agent_id = agent_id or "agent_0"
        prefix = f"{agent_id}/" if agent_id else ""

        scalars: dict[str, int | float] = {
            "Episode/Survival_Time": _episode_count(survival_time, "survival_time", 0),
            "Episode/Total_Reward": _finite_episode_metric(total_reward, "total_reward"),
            "Episode/Extrinsic_Reward": _finite_episode_metric(extrinsic_reward, "extrinsic_reward"),
            "Episode/Intrinsic_Reward": _finite_episode_metric(intrinsic_reward, "intrinsic_reward"),
            "Episode/Shaping_Reward": _finite_episode_metric(shaping_reward, "shaping_reward"),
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
            scalars["Episode/Composition_Reward"],
        )
        if total_reward != 0:
            scalars["Episode/Intrinsic_Ratio"] = _finite_episode_metric(intrinsic_reward / total_reward, "intrinsic_ratio")
        self._write_exact_scalars(episode, {prefix + tag: value for tag, value in scalars.items()})

        self.episodes_logged += 1

        # Auto-flush
        if self.episodes_logged % self.flush_every == 0:
            self.writer.flush()
            self.last_flush_episode = episode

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
            "survival_time",
            "total_reward",
            "extrinsic_reward",
            "intrinsic_reward",
            "shaping_reward",
            "composition_reward",
            "completion_reason",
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
                "survival_time": _episode_count(data["survival_time"], "survival_time", 1),
                "total_reward": _finite_episode_metric(data["total_reward"], "total_reward"),
                "extrinsic_reward": _finite_episode_metric(data["extrinsic_reward"], "extrinsic_reward"),
                "intrinsic_reward": _finite_episode_metric(data["intrinsic_reward"], "intrinsic_reward"),
                "shaping_reward": _finite_episode_metric(data["shaping_reward"], "shaping_reward"),
                "composition_reward": _finite_episode_metric(data["composition_reward"], "composition_reward"),
                "curriculum_stage": _episode_count(data.get("curriculum_stage", 1), "curriculum_stage", 0),
                "epsilon": _finite_episode_metric(data.get("epsilon", 0.0), "epsilon"),
                "intrinsic_weight": _finite_episode_metric(data.get("intrinsic_weight", 0.0), "intrinsic_weight"),
            }
            require_composition(
                metrics["total_reward"],
                metrics["extrinsic_reward"],
                metrics["intrinsic_reward"],
                metrics["shaping_reward"],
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
                    self.writer.add_text(
                        f"{lane.agent_id}/Episode/Terminal", f"{lane.terminal_id} ({lane.terminal_outcome})", batch.batch_episode
                    )
                    self.writer.add_scalar(
                        f"{lane.agent_id}/Episode/Success", float(lane.terminal_outcome == "success"), batch.batch_episode
                    )
            self._write_exact_scalars(
                batch.batch_episode,
                {"Batch/Vector_Ticks": batch.clocks.vector_ticks, "Batch/Live_Agent_Transitions": batch.clocks.eligible_transitions},
            )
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
            survival = _finite_episode_metric(event["survival_rate"], "survival_rate")
            progress = _finite_episode_metric(event["learning_progress"], "learning_progress")
            entropy = _finite_episode_metric(event["entropy"], "entropy")
            reason = event["reason"]
            if reason not in ("advance", "retreat"):
                raise ValueError("Unknown curriculum transition reason")
            metrics: dict[str, int | float] = {"Stage": stage, "Survival_Rate": survival, "Learning_Progress": progress, "Entropy": entropy}
            summary = (
                f"{reason.upper()} {previous}→{stage} | survival={survival:.3f}, learning={progress:.3f}, "
                f"entropy={entropy:.3f}, steps_at_stage={dwell}, lane={lane}, world_episode_seq={sequence}"
            )
            rows.append((f"{world}/Curriculum/", metrics, summary))

        for prefix, metrics, summary in rows:
            self._write_exact_scalars(episode, {prefix + label: value for label, value in metrics.items()})
            if hasattr(self.writer, "add_text"):
                self.writer.add_text(prefix + "Transition", summary, episode)

    def log_training_step(
        self,
        step: int,
        td_error: float | None = None,
        q_values: torch.Tensor | None = None,
        loss: float | None = None,
        rnd_prediction_error: float | None = None,
        agent_id: str = "agent_0",
    ):
        """Log per-training-step metrics.

        Args:
            step: Global training step
            td_error: Temporal difference error
            q_values: Q-value tensor for current state
            loss: Training loss (MSE for DQN)
            rnd_prediction_error: RND novelty detection error
            agent_id: Agent identifier (defaults to "agent_0" if empty)
        """
        # LOW-08: Provide default for empty agent_id
        agent_id = agent_id or "agent_0"
        prefix = f"{agent_id}/" if agent_id else ""

        if td_error is not None:
            self.writer.add_scalar(
                f"{prefix}Training/TD_Error",
                _finite_episode_metric(td_error, "td_error"),
                step,
                new_style=True,
                double_precision=True,
            )

        if loss is not None:
            self.writer.add_scalar(f"{prefix}Training/Loss", loss, step)

        if rnd_prediction_error is not None:
            self.writer.add_scalar(f"{prefix}Training/RND_Error", rnd_prediction_error, step)

        if q_values is not None and self.log_histograms:
            self.writer.add_histogram(f"{prefix}Training/Q_Values", q_values, step)
            self.writer.add_scalar(f"{prefix}Training/Q_Mean", q_values.mean().item(), step)
            self.writer.add_scalar(f"{prefix}Training/Q_Std", q_values.std().item(), step)

    def log_meters(
        self,
        episode: int,
        step: int,
        meters: dict[str, float],
        agent_id: str = "agent_0",
    ):
        """Log agent meter values (health, energy, etc.).

        Args:
            episode: Current episode
            step: Step within episode
            meters: Dict of meter_name -> value (0.0-1.0)
            agent_id: Agent identifier (defaults to "agent_0" if empty)
        """
        # LOW-08: Provide default for empty agent_id
        agent_id = agent_id or "agent_0"
        prefix = f"{agent_id}/" if agent_id else ""

        # HIGH-06: Use larger multiplier (10000) to prevent collision when episodes > 1000 steps
        # L3 config has 1440-step episodes, so 1000 multiplier causes non-monotonic x-axis
        global_step = episode * 10000 + step

        for meter_name, value in meters.items():
            self.writer.add_scalar(f"{prefix}Meters/{meter_name.capitalize()}", value, global_step)

    def log_network_stats(
        self,
        episode: int,
        q_network: torch.nn.Module,
        target_network: torch.nn.Module | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        agent_id: str = "agent_0",
    ):
        """Log network weights, gradients, and optimizer state.

        Args:
            episode: Current episode
            q_network: Main Q-network
            target_network: Target network (for DQN)
            optimizer: Optimizer instance
            agent_id: Agent identifier (defaults to "agent_0" if empty)
        """
        if not self.log_histograms and not self.log_gradients:
            return

        # LOW-08: Provide default for empty agent_id
        agent_id = agent_id or "agent_0"
        prefix = f"{agent_id}/" if agent_id else ""

        # Log weight distributions
        if self.log_histograms:
            for name, param in q_network.named_parameters():
                clean_name = name.replace(".", "/")
                self.writer.add_histogram(f"{prefix}Weights/{clean_name}", param.data, episode)

        # Log gradient norms
        if self.log_gradients:
            total_norm = 0.0
            for param in q_network.parameters():
                if param.grad is not None:
                    total_norm += param.grad.data.norm(2).item() ** 2
            total_norm = total_norm**0.5
            self.writer.add_scalar(f"{prefix}Gradients/Total_Norm", total_norm, episode)

        # Log learning rate
        if optimizer is not None:
            lr = optimizer.param_groups[0]["lr"]
            self.writer.add_scalar(f"{prefix}Training/Learning_Rate", lr, episode)

    def log_affordance_usage(
        self,
        episode: int,
        affordance_counts: dict[str, int],
        agent_id: str = "agent_0",
    ):
        """Log affordance usage statistics.

        Args:
            episode: Current episode
            affordance_counts: Dict of affordance_name -> visit_count
            agent_id: Agent identifier (defaults to "agent_0" if empty)
        """
        # LOW-08: Provide default for empty agent_id
        agent_id = agent_id or "agent_0"
        prefix = f"{agent_id}/" if agent_id else ""

        for affordance, count in affordance_counts.items():
            self.writer.add_scalar(f"{prefix}Affordances/{affordance}", count, episode)

    def log_custom_action_usage(
        self,
        episode: int,
        action_counts: dict[str, int],
        agent_id: str = "agent_0",
    ):
        """Log custom action usage statistics (REST, MEDITATE, etc.).

        Args:
            episode: Current episode
            action_counts: Dict of action_name -> use_count
            agent_id: Agent identifier (defaults to "agent_0" if empty)
        """
        # LOW-08: Provide default for empty agent_id
        agent_id = agent_id or "agent_0"
        prefix = f"{agent_id}/" if agent_id else ""

        for action, count in action_counts.items():
            self.writer.add_scalar(f"{prefix}CustomActions/{action}", count, episode)

    def log_modifier_effects(
        self,
        episode: int,
        modifier_values: dict[str, float],
        agent_id: str = "agent_0",
    ):
        """Log DAC modifier effects (context-sensitive reward adjustments).

        MED-10: Added support for logging modifier values from DAC modifiers.

        Args:
            episode: Current episode
            modifier_values: Dict of modifier_name -> multiplier_value
            agent_id: Agent identifier (defaults to "agent_0" if empty)
        """
        # LOW-08: Provide default for empty agent_id
        agent_id = agent_id or "agent_0"
        prefix = f"{agent_id}/" if agent_id else ""

        for modifier_name, value in modifier_values.items():
            self.writer.add_scalar(f"{prefix}Modifiers/{modifier_name}", value, episode)

    def log_reward_component_means(
        self, *, step: int, components: Mapping[str, torch.Tensor], intrinsic_weight: torch.Tensor | None
    ) -> None:
        """Publish the per-step batch means without rounding the reward ledger to float32."""
        scalars = {
            f"agent_0/Rewards/{name.capitalize()}_Mean": components[name].mean(dtype=torch.float64).item()
            for name in ("extrinsic", "intrinsic", "shaping", "composition")
        }
        if "intrinsic_raw" in components:
            scalars["agent_0/Rewards/Intrinsic_Raw_Mean"] = components["intrinsic_raw"].mean(dtype=torch.float64).item()
        if intrinsic_weight is not None:
            scalars["agent_0/Rewards/Intrinsic_Weight_Mean"] = intrinsic_weight.mean(dtype=torch.float64).item()
        self._write_exact_scalars(step, scalars)

    def log_custom_metric(
        self,
        tag: str,
        value: float,
        step: int,
        agent_id: str = "agent_0",
    ):
        """Log custom metric (catch-all for experiments).

        Args:
            tag: Metric name (e.g., "Debug/StateEntropy")
            value: Metric value
            step: X-axis value (episode or global step)
            agent_id: Agent identifier (defaults to "agent_0" if empty)
        """
        # LOW-08: Provide default for empty agent_id
        agent_id = agent_id or "agent_0"
        prefix = f"{agent_id}/" if agent_id else ""
        self.writer.add_scalar(f"{prefix}{tag}", value, step)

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
