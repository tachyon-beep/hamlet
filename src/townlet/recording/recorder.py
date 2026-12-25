"""Bounded episode capture with a fenced, durable background drain."""

import copy
import hashlib
import logging
import os
import queue
import tempfile
import threading
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path

import msgpack  # type: ignore[import-untyped]
import torch

from townlet.config.run_config import RecordingConfig
from townlet.recording.codec import RecordingCodec
from townlet.recording.data_structures import (
    RECORDING_FORMAT_VERSION,
    EpisodeEndMarker,
    EpisodeMetadata,
    RecordedPosition,
    RecordedStep,
    validate_recording_episode,
)
from townlet.recording.receipts import (
    RecordingDrainError,
    RecordingPublicationError,
    RecordingQueueFullError,
    RecordingReceipt,
    RecordingTicket,
    RecordingWriteError,
    StorageMode,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Capture:
    frame: RecordedStep
    sequence: int
    ticket: RecordingTicket


@dataclass(frozen=True)
class _Boundary:
    marker: EpisodeEndMarker
    ticket: RecordingTicket
    accepted_frames: int
    start: RecordedPosition | None


@dataclass(frozen=True)
class _Discard:
    """The bound episode was never committed; its provisional frames are dropped."""


def _recorded_position(position: torch.Tensor, dtype: torch.dtype) -> RecordedPosition:
    # tolist() erases tensor precision, even for an empty aspatial position.
    if not isinstance(position, torch.Tensor):
        raise TypeError("Recording positions must be a tensor")
    if position.dtype != dtype:
        raise ValueError(f"Recording position tensor has dtype {position.dtype}, expected {dtype} for the substrate")
    return tuple(position.tolist())


class EpisodeRecorder:
    """Non-blocking bounded admission; close resolves every accepted item.

    One recorder captures one world lane of one run, in a namespace of its own
    under the recording root. A missing database is an explicit file-only mode,
    never an I/O fallback.
    """

    def __init__(self, config: RecordingConfig, output_dir: Path, database, curriculum, *, run_id, lane, locator_root):
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("A recorder requires a nonempty exact run ID")
        if type(lane) is not int or lane < 0:
            raise ValueError("Recording lane must be a nonnegative integer")
        self.config, self.database, self.curriculum = config, database, curriculum
        self.run_id, self.lane = run_id, lane
        # Store locators to the actual sink, not an alias that might break
        # when the checkpoint store is moved to another path.
        root, locator = Path(output_dir).absolute().resolve(), Path(locator_root).absolute().resolve()
        if not root.is_relative_to(locator):
            raise ValueError("Recording output directory escapes the locator root")
        namespace = hashlib.sha256(run_id.encode("utf-8")).hexdigest()
        self.output_dir = root / f"run-{namespace}" / f"lane-{lane}"
        if not self.output_dir.resolve().is_relative_to(root.resolve()):
            raise ValueError("Scoped output namespace escapes its recording root")
        self._admission = threading.RLock()
        self._shutdown_lock = threading.Lock()
        self._closing = False
        self._shutdown_result = None
        self._shutdown_error = None
        self._sequence = 0
        self._active_episode: int | None = None
        self._start: RecordedPosition | None = None
        self._open_frames = 0
        self.queue: queue.Queue = queue.Queue(maxsize=config.max_queue_size)
        self.writer = RecordingWriter(
            self.queue, config, self.output_dir, database, curriculum, run_id=run_id, lane=lane, recordings_root=locator
        )
        self.writer_thread = threading.Thread(target=self.writer.writer_loop, daemon=True, name="RecordingWriter")
        self.writer_thread.start()

    def _ensure_accepting(self):
        if self._closing:
            raise RuntimeError("Recording admission is closed")
        if self.writer.errors:
            error = self.writer.errors[0]
            raise RecordingWriteError(error=error, output_dir=self.config.output_dir) from error

    def _admit(self, item: _Capture | _Boundary, episode: int) -> None:
        try:
            self.queue.put_nowait(item)
        except queue.Full as error:
            raise RecordingQueueFullError(episode=episode, max_queue_size=self.config.max_queue_size) from error

    def begin_episode(self, episode, *, start: torch.Tensor, position_dtype: torch.dtype):
        """Bind the next frames to ``episode``. ``start`` is where the recorded world's actor stood before its first decision."""
        with self._admission:
            self._ensure_accepting()
            if type(episode) is not int or episode < 0:
                raise ValueError("Recording episode must be a nonnegative integer")
            if self._active_episode is not None or self._open_frames:
                raise ValueError("Recording episode is already bound or has provisional frames")
            position = _recorded_position(start, position_dtype)
            # A world without places has an empty position, which the recording keeps as null.
            self._start = None
            if position:
                self._start = position
            self._active_episode = episode

    def record_bound_step(
        self,
        step,
        positions,
        state,
        action,
        reward,
        extrinsic_reward,
        intrinsic_reward,
        shaping_reward,
        composition_reward,
        done,
        q_values,
        epsilon,
        action_masks,
        time_of_day,
        interaction_progress,
        *,
        interaction,
        active_effects,
        events,
        reward_inputs,
        successor_action_masks,
        adjustment_reward,
        position_dtype: torch.dtype,
    ):
        """Capture one frame of the bound episode and return its ticket."""
        return self._capture(
            step,
            positions,
            state,
            action,
            reward,
            extrinsic_reward,
            intrinsic_reward,
            shaping_reward,
            composition_reward,
            done,
            q_values,
            epsilon,
            action_masks,
            time_of_day,
            interaction_progress,
            interaction=interaction,
            active_effects=active_effects,
            events=events,
            reward_inputs=reward_inputs,
            successor_action_masks=successor_action_masks,
            adjustment_reward=adjustment_reward,
            position_dtype=position_dtype,
        )

    def _capture(
        self,
        step,
        positions,
        state,
        action,
        reward,
        extrinsic_reward,
        intrinsic_reward,
        shaping_reward,
        composition_reward,
        done,
        q_values,
        epsilon,
        action_masks,
        time_of_day,
        interaction_progress,
        *,
        interaction,
        active_effects,
        events,
        reward_inputs,
        successor_action_masks,
        adjustment_reward,
        position_dtype: torch.dtype,
    ):
        with self._admission:
            self._ensure_accepting()
            if self._active_episode is None:
                raise ValueError("Capture requires begin_episode")
            position = _recorded_position(positions, position_dtype)
            q_tuple = None
            if q_values is not None:
                q_tuple = tuple(q_values.tolist() if isinstance(q_values, torch.Tensor) else q_values)
            mask_tuple = tuple(action_masks.tolist() if isinstance(action_masks, torch.Tensor) else action_masks)
            successor = tuple(
                successor_action_masks.tolist() if isinstance(successor_action_masks, torch.Tensor) else successor_action_masks
            )
            frame = RecordedStep(
                step=step,
                position=position,
                state=tuple(state.tolist()),
                action=action,
                interaction=interaction,
                active_effects=active_effects,
                events=events,
                reward_inputs=reward_inputs,
                successor_action_masks=successor,
                adjustment_reward=adjustment_reward,
                reward=reward,
                extrinsic_reward=extrinsic_reward,
                intrinsic_reward=intrinsic_reward,
                shaping_reward=shaping_reward,
                composition_reward=composition_reward,
                done=done,
                q_values=q_tuple,
                epsilon=epsilon,
                action_masks=mask_tuple,
                time_of_day=time_of_day,
                interaction_progress=interaction_progress,
            )
            ticket = RecordingTicket(self._sequence, self._active_episode, self.lane)
            self._admit(_Capture(frame, self._sequence, ticket), ticket.episode)
            self._sequence += 1
            self._open_frames += 1
            return ticket

    def finish_episode(self, metadata: EpisodeMetadata):
        with self._admission:
            self._ensure_accepting()
            frozen = copy.deepcopy(metadata)
            episode = frozen.episode_id
            if type(episode) is not int or episode < 0:
                raise ValueError("Recording episode must be a nonnegative integer")
            if self._active_episode is None:
                raise ValueError("Episode end requires begin_episode")
            if episode != self._active_episode:
                raise ValueError("Episode end conflicts with the bound recording episode")
            ticket = RecordingTicket(self._sequence, episode, self.lane)
            self._admit(_Boundary(EpisodeEndMarker(metadata=frozen), ticket, self._open_frames, self._start), episode)
            self._sequence += 1
            self._active_episode = None
            self._open_frames = 0
            return ticket

    def discard_episode(self):
        """Drop the bound episode's provisional frames; the episode was never committed.

        Admission is non-blocking and never raises: a closed recorder has nothing to drop, and a
        full queue leaves the frames unended for the drain to report.
        """
        with self._admission:
            if self._closing or self._active_episode is None:
                return
            try:
                self.queue.put_nowait(_Discard())
            except queue.Full:
                logger.error("Recording queue full, episode %s frames left unended", self._active_episode)
                return
            self._active_episode = None
            self._open_frames = 0

    def flush_completed_episodes(self) -> None:
        """Wait for the accepted recording queue at a checkpoint boundary."""
        with self._admission:
            if self._active_episode is not None:
                raise RuntimeError("Cannot checkpoint an open recording episode")
        self.queue.join()
        if self.writer.errors:
            errors = tuple(self.writer.errors)
            raise RecordingDrainError(self.run_id, tuple(self.writer.receipts), errors, output_dir=self.config.output_dir) from errors[0]

    def shutdown(self):
        """Close admission, drain accepted work in order and join the writer."""
        with self._shutdown_lock:
            if self._shutdown_error is not None:
                raise self._shutdown_error
            if self._shutdown_result is not None:
                return self._shutdown_result
            with self._admission:
                self._closing = True
                empty_binding = self._active_episode is not None and self._open_frames == 0
            self.writer.stop()
            self.writer_thread.join()
            receipts = tuple(self.writer.receipts)
            errors = list(self.writer.errors)
            if self.writer.running or self.queue.unfinished_tasks:
                errors.append(RuntimeError("Recording writer exited without resolving all accepted queue work"))
            if empty_binding:
                errors.append(ValueError(f"Bound episode {self._active_episode} has no end marker"))
            if errors:
                self._shutdown_error = RecordingDrainError(self.run_id, receipts, errors, output_dir=self.config.output_dir)
                raise self._shutdown_error from errors[0]
            self._shutdown_result = receipts
            return receipts


class RecordingWriter:
    """Single queue owner; I/O failure resolves work and never abandons drain."""

    def __init__(
        self, queue: queue.Queue, config: RecordingConfig, output_dir: Path, database, curriculum, *, run_id, lane, recordings_root
    ):
        self.queue, self.config, self.output_dir = queue, config, Path(output_dir).absolute()
        self.periodic = config.criteria.periodic
        self.codec = RecordingCodec(config.compression)
        self.database, self.curriculum = database, curriculum
        self.run_id, self.lane = run_id, lane
        self.recordings_root = Path(recordings_root)
        self.storage_mode: StorageMode
        if database is None:
            self.storage_mode = "file_only"
        else:
            self.storage_mode = "indexed"
        self.episode_buffer: list[RecordedStep] = []
        self._frame_tickets: list[RecordingTicket] = []
        self._frame_sequences: list[int] = []
        self.receipts: list[RecordingReceipt] = []
        self.errors: list[Exception] = []
        self.running = True
        self._publication_path: Path | None = None
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def writer_loop(self):
        while True:
            try:
                item = self.queue.get()
            except queue.ShutDown:
                break
            try:
                if isinstance(item, _Capture):
                    self.episode_buffer.append(item.frame)
                    self._frame_tickets.append(item.ticket)
                    self._frame_sequences.append(item.sequence)
                elif isinstance(item, _Discard):
                    self._resolve(self._frame_tickets, "discarded", None, None, None)
                    self.episode_buffer.clear()
                    self._frame_tickets.clear()
                    self._frame_sequences.clear()
                elif isinstance(item, _Boundary):
                    self._process_episode_end(item.marker.metadata, item.ticket, item.accepted_frames, item.start)
                else:
                    self.errors.append(TypeError("Unsupported recording queue item"))
            finally:
                self.queue.task_done()
        if self.episode_buffer:
            error = ValueError(f"Missing episode-end marker for accepted sequences {tuple(self._frame_sequences)}")
            self.errors.append(error)
            self._resolve(self._frame_tickets, "failed", None, None, error)
        self.running = False

    def _resolve(self, tickets, status, path, index_id, error):
        self.receipts.extend(RecordingReceipt(ticket, status, path, index_id, error, self.storage_mode) for ticket in tickets)

    def _process_episode_end(self, metadata, ticket, accepted_frames, start):
        tickets = [*self._frame_tickets, ticket]
        self._publication_path = None
        self._end_sequence = ticket.sequence
        try:
            if accepted_frames != len(self.episode_buffer):
                raise ValueError(f"Incomplete recording capture: accepted={accepted_frames}, actual={len(self.episode_buffer)}")
            # Validate even unselected work; incomplete accepted capture is an error.
            payload = self._payload(metadata, start)
            validate_recording_episode(payload, expected_episode_id=metadata.episode_id)
            if self._should_record_episode(metadata):
                path, index_id = self._write_episode(metadata, start)
                self._resolve(tickets, "persisted", path, index_id, None)
            else:
                logger.debug("Skipped episode %s (not selected by periodic criterion)", metadata.episode_id)
                self._resolve(tickets, "not_selected", None, None, None)
        except Exception as error:
            if not isinstance(error, RecordingPublicationError):
                error = RecordingPublicationError(
                    phase="admission",
                    cause=error,
                    path=self._publication_path,
                    index_id=None,
                    canonical_state="not_attempted",
                    index_state="not_attempted",
                )
            self.errors.append(error)
            self._resolve(tickets, "failed", self._publication_path, None, error)
        finally:
            self.episode_buffer.clear()
            self._frame_tickets.clear()
            self._frame_sequences.clear()

    def _should_record_episode(self, metadata: EpisodeMetadata) -> bool:
        """Periodic selection is the only declared criterion."""
        return metadata.episode_id % self.periodic.interval == 0

    def _payload(self, metadata, start):
        return {
            "version": RECORDING_FORMAT_VERSION,
            "metadata": asdict(metadata),
            "start_position": start,
            "steps": [asdict(step) for step in self.episode_buffer],
            "affordances": metadata.affordance_layout,
        }

    def _write_episode(self, metadata: EpisodeMetadata, start: RecordedPosition | None):
        phase = "admission"
        index_id = None
        canonical_state = index_state = "not_attempted"
        try:
            with ExitStack() as guards:
                if self.database is not None:
                    guards.enter_context(
                        self.database.recording_publication(run_id=self.run_id, episode_id=metadata.episode_id, lane=self.lane)
                    )
                phase = "artifact"
                payload = self._payload(metadata, start)
                validate_recording_episode(payload, expected_episode_id=metadata.episode_id)
                serialized = msgpack.packb(payload, use_bin_type=True)
                compressed = self.codec.encode(serialized)
                final_path = self.output_dir / f"episode_{metadata.episode_id:06d}{self.codec.suffix}"
                self._publish_file(final_path, compressed)
                self._verify_artifact(final_path, compressed, metadata.episode_id)
                if self.database is not None:
                    phase = "index"
                    final_done = False
                    if self.episode_buffer:
                        final_done = self.episode_buffer[-1].done
                    index_id = self.database.insert_scoped_recording(
                        run_id=self.run_id,
                        lane=self.lane,
                        sequence=self._end_sequence,
                        file_path=str(final_path.relative_to(self.recordings_root)),
                        file_sha256=hashlib.sha256(compressed).hexdigest(),
                        codec=self.codec.value,
                        frame_count=len(self.episode_buffer),
                        final_done=final_done,
                        metadata=metadata,
                        reason="periodic",
                        file_size=len(serialized),
                        compressed_size=len(compressed),
                    )
                    index_state = "confirmed"
                phase = "reconciliation"
                self._verify_artifact(final_path, compressed, metadata.episode_id)
            logger.info("Recorded episode %s, run %r, lane %s", metadata.episode_id, self.run_id, self.lane)
            return final_path, index_id
        except Exception as error:
            cause = error
            pending: list[BaseException] = [error]
            observation = None
            while pending:
                candidate = pending.pop(0)
                if isinstance(candidate, RecordingPublicationError):
                    observation = candidate
                    break
                if isinstance(candidate, BaseExceptionGroup):
                    pending[0:0] = candidate.exceptions
            if observation is not None:
                phase = observation.phase
                if observation is error:
                    cause = observation.cause
                # A cleanup group must remain whole: its primary observations
                # are retained without discarding any publication/release cause.
                canonical_state, index_state = observation.canonical_state, observation.index_state
                if observation.index_id is not None:
                    index_id = observation.index_id
            raise RecordingPublicationError(
                phase=phase,
                cause=cause,
                path=self._publication_path,
                index_id=index_id,
                canonical_state=canonical_state,
                index_state=index_state,
            ) from error

    def _publish_file(self, path, data):
        descriptor, temporary_name = tempfile.mkstemp(prefix=".recording-", dir=path.parent)
        temporary = Path(temporary_name)
        primary_error = None
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(data)
                stream.flush()
            os.link(temporary, path)
            self._publication_path = path
        except Exception as error:
            primary_error = error
            raise
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except Exception as cleanup:
                if primary_error is not None:
                    raise ExceptionGroup("Recording publication and temporary cleanup failed", [primary_error, cleanup]) from primary_error
                raise

    def _verify_artifact(self, path, expected, episode):
        published = path.read_bytes()
        if published != expected:
            raise OSError("Published recording bytes differ from the durable capture")
        readback = self.codec.decode(published)
        validate_recording_episode(msgpack.unpackb(readback, raw=False), expected_episode_id=episode)

    def stop(self):
        self.queue.shutdown(immediate=False)
