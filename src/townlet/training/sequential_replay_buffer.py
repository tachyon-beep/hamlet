"""
Sequential Replay Buffer for LSTM Training.

CRIT-07: Updated to use single 'rewards' field for DAC-composed totals.
Episodes store pre-composed total rewards with optional component breakdown.

The current exact artifact carries compact observation rows and the successor
of the last sampled index required for the boundary bootstrap.

Unlike standard replay buffers that sample individual transitions,
this buffer stores complete episodes and samples sequences of consecutive
transitions to maintain temporal structure for recurrent networks.
"""

from __future__ import annotations

import gc
import math
import random
from collections import deque  # MED-02: Use deque for O(1) popleft
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from types import MappingProxyType
from typing import Any, SupportsFloat, cast

import numpy as np
import torch
from pydantic import TypeAdapter

from townlet.exploration.rng_custody import RNGOperation, process_rng_domain
from townlet.training import per_sampling
from townlet.training.replay_contract import (
    AnchorTransitionPriority,
    HistoricalLegalityUnavailable,
    PreparedReplay,
    ReplayBatch,
    ReplayPrefix,
    ReplayReadiness,
    ReplayRequest,
    SamplingReceipt,
    SequentialPrioritizedReplayPolicy,
    SequentialReplayPolicy,
    SequentialReplayRequest,
    SequentialUniformReplayPolicy,
    StagedReplayData,
    WindowMeanPriority,
    _ReplayPrefixStopError,
    clone_transport,
    replay_device_prepare,
    replay_device_sample,
    replay_local,
    replay_mutation,
    replay_read,
)
from townlet.training.replay_stages import PriorityRule, StagedReplay, check_stage, mapped_priorities
from townlet.training.reward_evidence import RewardLayout, layout_record, require_evidence, require_layout

Episode = dict[str, Any]

# Equal-width NumPy dtypes may expose distinct scalar classes (for example
# C long and long long). Enumerate the native classes before accepting input.
_SEQUENCE_INTEGER_TYPES = (int, *(np.dtype(code).type for code in np.typecodes["AllInteger"]))
_PRIORITY_NUMBER_TYPES = (*_SEQUENCE_INTEGER_TYPES, float, *(np.dtype(code).type for code in np.typecodes["Float"]))

SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION = 19  # Each episode records the practice stage it was collected in.
SEQUENTIAL_REPLAY_BUFFER_KIND = "sequential"
_UNCONFIGURED_FORMAT_VERSION = 6
_ROW_TRANSPORT_KEYS = frozenset({"replay_kind", "format_version", "capacity", "num_transitions", "episodes"})
SEQUENTIAL_REPLAY_BUFFER_STATE_KEYS = _ROW_TRANSPORT_KEYS | {
    "reward_layout",
    "action_dim",
    "legality_mode",
    "replay_options",
    "next_episode_id",
    "next_transition_id",
}
SEQUENTIAL_EPISODE_KEYS = frozenset({"observations", "actions", "rewards", "dones", "next_observations"})
_CURRENT_EPISODE_KEYS = SEQUENTIAL_EPISODE_KEYS | {
    "next_action_masks",
    "legality_recorded",
    "episode_id",
    "start_offset",
    "original_length",
    "transition_ids",
    "collected_stage",
}
_MAX_ID = 2**63 - 1
SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION = 21  # Each episode carries the priority its undrawn windows start at.
_SEQUENTIAL_POLICY_ADAPTER: TypeAdapter[SequentialReplayPolicy] = TypeAdapter(SequentialReplayPolicy)
_PRIORITY_EPSILON = 1e-6
_INITIAL_PRIORITY = 1.0
_RNG_FAMILIES = {name: getattr(np.random, name) for name in ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64")}
_PRIORITY_KEYS = frozenset(
    "priority_state_version alpha beta_initial beta beta_annealing beta_episode_horizon completed_episodes origin "
    "sampling_mode objective_unit weight_rule weight_normalization unit_identity_rule new_unit_priority_rule initial_priority "
    "priority_epsilon max_priority floor_lowered remapped start_priorities next_unit_id initialization rng domains".split()
)


@dataclass(frozen=True)
class _PriorityConfig:
    alpha: float
    beta_initial: float
    beta_annealing: bool
    beta_episode_horizon: int
    origin: str


@dataclass(frozen=True)
class _PriorityDomain:
    sequence_length: int
    window_keys: tuple[tuple[int, int, int], ...]
    unit_ids: tuple[int, ...]
    priorities: np.ndarray


@dataclass(frozen=True)
class _PriorityState:
    config: _PriorityConfig
    beta: float
    completed_episodes: int
    rng: np.random.Generator
    max_priority: float
    floor_lowered: bool  # A stage-change rule has put priorities below the values this learner assigns itself.
    remapped: bool  # A stage-change rule has moved some priority.
    starts: Mapping[int, float]  # episode_id -> maximum when it was collected, as mapped by every later change.
    next_unit_id: int
    domains: tuple[_PriorityDomain, ...]
    initialization: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class SequentialReplayBatch(ReplayBatch):
    def __post_init__(self) -> None:
        ReplayBatch.__post_init__(self)
        if self.observations.ndim != 3:
            raise ValueError("sequential batches require [B,L,D] observations")


@dataclass(frozen=True)
class _SequentialRestoreCandidate:
    num_transitions: int
    episodes: deque[Episode]


@dataclass(frozen=True)
class _ValidatedSequentialState:
    num_transitions: int
    episodes: tuple[Episode, ...]
    capacity: int


@dataclass(frozen=True)
class _ValidatedCapturedState(_ValidatedSequentialState):
    reward_layout: RewardLayout | None
    action_dim: int
    legality_mode: str
    replay_options: SequentialReplayPolicy
    next_episode_id: int
    next_transition_id: int
    priority: _PriorityState | None


@dataclass(frozen=True)
class _PreparedSequenceState(_SequentialRestoreCandidate):
    capacity: int
    device: torch.device
    configured: bool
    action_dim: int | None
    legality_mode: str
    replay_options: SequentialReplayPolicy | None
    next_episode_id: int
    next_transition_id: int
    priority: _PriorityState | None


class _ValidationPrefix(ReplayPrefix):
    """Evaluate reached ordinary CPU checks before admitting later CUDA work."""

    def require(self, check: Callable[[], bool], message: str, values: tuple[object, ...]) -> None:
        if all(type(value) is torch.Tensor and value.device.type == "cpu" for value in values):
            if not check():
                raise ValueError(message)
        super().require(check, message, values)


def _require_plain_payload(value: object) -> None:
    """Accept concrete data and read-only views over concrete dictionaries before tensor access."""
    active: set[int] = set()
    checked: set[int] = set()

    def visit(node: object) -> None:
        kind = type(node)
        if node is None or any(kind is allowed for allowed in (str, bool, int, float, bytes)):
            return
        if kind is torch.Tensor:
            if object.__getattribute__(node, "__dict__"):
                raise ValueError("recurrent replay requires plain tensors without instance overrides")
            return
        if kind is MappingProxyType:
            # A proxy can delegate every mapping operation to arbitrary Python.
            # Inspect the interpreter-held referent before invoking the mapping.
            referents = gc.get_referents(node)
            if len(referents) != 1 or not any(type(referents[0]) is allowed for allowed in (dict, MappingProxyType)):
                raise ValueError("recurrent replay requires a read-only view over a plain dictionary")
            visit(referents[0])
            return
        if not any(kind is allowed for allowed in (dict, list, tuple, deque)):
            raise ValueError("recurrent replay requires plain built-in containers, scalars and tensors")
        identity = id(node)
        if identity in active:
            raise ValueError("recurrent replay payload must be acyclic")
        if identity in checked:
            return
        active.add(identity)
        if type(node) is dict:
            for key, item in node.items():
                if type(key) is not str:
                    raise ValueError("recurrent replay requires plain string mapping keys")
                visit(item)
        elif isinstance(node, (list, tuple, deque)):
            for item in node:
                visit(item)
        active.remove(identity)
        checked.add(identity)

    visit(value)


def _parse_options(value: object) -> SequentialReplayPolicy:
    _require_plain_payload(value)
    if not isinstance(value, Mapping):
        raise ValueError("replay_options must be a tagged sequential replay policy")
    return _SEQUENTIAL_POLICY_ADAPTER.validate_python(dict(value))


def decode_sequential_replay_policy(value: object, *, format_version: int) -> SequentialReplayPolicy:
    """Read the tagged wire policy before a checkpoint is admitted to an owner."""
    policy = _parse_options(value)
    if policy.type == "sequential_prioritized":
        expected = SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION
    else:
        expected = SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION
    if type(format_version) is not int or format_version != expected:
        raise ValueError("Sequential checkpoint replay_options tag disagrees with its format_version")
    return policy


def _require_plain_episode(episode: object) -> None:
    """Reject non-mappings before iteration can dispatch tensor kernels or user code."""
    if type(episode) is not dict and type(episode) is not MappingProxyType:
        raise ValueError("recurrent replay requires a plain episode mapping")
    _require_plain_payload(episode)


def _require_priority_material(state: _PriorityState) -> None:
    if type(state) is not _PriorityState or type(state.config) is not _PriorityConfig or type(state.domains) is not tuple:
        raise ValueError("recurrent replay requires concrete priority state")
    for field in fields(_PriorityConfig):
        _require_plain_payload(getattr(state.config, field.name))
    _require_plain_payload((state.beta, state.completed_episodes, state.max_priority, state.next_unit_id, state.initialization))
    if type(state.rng) is not np.random.Generator or not any(type(state.rng.bit_generator) is family for family in _RNG_FAMILIES.values()):
        raise ValueError("recurrent replay requires a concrete portable priority generator")
    if type(state.starts) is not dict or any(type(key) is not int or type(value) is not float for key, value in state.starts.items()):
        raise ValueError("recurrent priority requires one plain start priority per episode")
    if type(state.initialization) is not dict and type(state.initialization) is not MappingProxyType:
        raise ValueError("priority initialization must be a concrete mapping")
    for domain in state.domains:
        if type(domain) is not _PriorityDomain or type(domain.priorities) is not np.ndarray or domain.priorities.dtype != np.float64:
            raise ValueError("recurrent replay requires concrete numeric priority domains")
        if type(domain.sequence_length) is not int or type(domain.window_keys) is not tuple or type(domain.unit_ids) is not tuple:
            raise ValueError("recurrent priority requires concrete integer domain metadata")
        if any(type(value) is not int for value in domain.unit_ids) or any(
            type(key) is not tuple or len(key) != 3 or any(type(value) is not int for value in key) for key in domain.window_keys
        ):
            raise ValueError("recurrent priority requires integer unit IDs and endpoint triples")


class SequentialReplayBuffer(StagedReplay):
    """
    Replay buffer that maintains temporal structure for LSTM training.

    Episodes store the delivered reward in a single 'rewards' field.

    Stores complete episodes and samples sequences of consecutive transitions.
    This is essential for training recurrent networks which need temporal context.

    Attributes:
        capacity: Maximum number of transitions to store
        device: Device to store tensors on
        episodes: List of stored episodes (each is a dict of tensors)
        num_transitions: Total number of transitions stored
    """

    _local_cuda_contracts = MappingProxyType(
        {
            "serialize": "SEQUENTIAL_REPLAY_BUFFER_SERIALIZE_CUDA",
            "validate_serialized": "SEQUENTIAL_REPLAY_BUFFER_VALIDATE_SERIALIZED_CUDA",
            "update_priorities": "SEQUENTIAL_REPLAY_BUFFER_UPDATE_PRIORITIES_CUDA",
            "store_episode": "SEQUENTIAL_REPLAY_BUFFER_STORE_EPISODE_CUDA",
            "store_captured_episode": "SEQUENTIAL_REPLAY_BUFFER_STORE_CAPTURED_EPISODE_CUDA",
        }
    )

    def __init__(self, capacity: int, device: torch.device, *, reward_layout: RewardLayout | None = None):
        """
        Initialize sequential replay buffer.

        Args:
            capacity: Maximum number of transitions to store
            device: Device to store tensors on (CPU or CUDA)

        Raises:
            ValueError: If capacity <= 0
        """
        # LOW-02: Validate positive capacity
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("Buffer capacity must be positive and a concrete integer")

        if type(device) is not torch.device or device.type not in ("cpu", "cuda"):
            raise ValueError("replay custody requires a concrete CPU or CUDA torch.device")

        self.capacity = capacity
        self.reward_layout = reward_layout
        self.device = device
        self.episodes: deque[Episode] = deque()  # MED-02: deque for O(1) popleft
        self.num_transitions = 0
        self._configured = False
        self.action_dim: int | None = None
        self.legality_mode = "legacy"
        self.replay_options: SequentialReplayPolicy | None = None
        self.next_episode_id = self.next_transition_id = 0
        self._priority: _PriorityState | None = None
        self._init_device_custody(device)

    def _highest_stage(self) -> int:
        if not self._configured:
            raise ValueError("eligible stages require configured replay; the unconfigured row transport records no stage")
        stages: list[int] = [episode["collected_stage"] for episode in self.episodes]
        return max([-1, *stages])

    def _eligible_episodes(self) -> Sequence[Episode]:
        eligible = self._eligible_stages
        if eligible is None:
            return self.episodes
        return [episode for episode in self.episodes if eligible[episode["collected_stage"]]]

    @replay_read
    def __len__(self) -> int:
        """Return number of episodes stored."""
        return len(self.episodes)

    @replay_mutation
    def clear(self) -> None:
        """Reset buffer to empty state and deallocate all episode storage.

        Clears the episode deque and resets transition count to 0.
        Buffer can be reused after clearing.
        """
        empty: deque[Episode] = deque()
        priority = self._empty_priority()
        self.episodes = empty
        self.num_transitions = 0
        self._priority = priority

    @replay_read
    def stats(self) -> dict[str, Any]:
        """Return buffer statistics for introspection.

        Returns:
            Dictionary with keys:
                - size: Total number of transitions stored (same as num_transitions)
                - capacity: Maximum buffer capacity in transitions
                - occupancy_ratio: num_transitions / capacity (0.0 to 1.0)
                - memory_bytes: Approximate memory usage in bytes
                - device: Device string (e.g., 'cpu', 'cuda:0')
                - num_episodes: Number of episodes stored
                - num_transitions: Total transitions across all episodes
        """
        # Calculate memory usage across all episodes
        memory_bytes = 0
        for episode in self.episodes:
            for tensor in episode.values():
                if isinstance(tensor, torch.Tensor):
                    memory_bytes += tensor.element_size() * tensor.numel()

        # Calculate occupancy ratio
        occupancy_ratio = self.num_transitions / self.capacity if self.capacity > 0 else 0.0

        return {
            "size": self.num_transitions,
            "capacity": self.capacity,
            "occupancy_ratio": occupancy_ratio,
            "memory_bytes": memory_bytes,
            "device": str(self.device),
            "num_episodes": len(self.episodes),
            "num_transitions": self.num_transitions,
            "retained_transitions": self.retained_transitions,
            "legacy_transport_transitions": self.legacy_transport_transitions,
            **({} if self._priority is None else {"beta": self._priority.beta, "max_priority": self._priority.max_priority}),
        }

    @replay_local(mutation=True, ordinary_serialization=False)
    def store_episode(self, episode: Mapping[str, Any]) -> None:
        """
        Store a complete episode from a plain dictionary or a read-only view over one.

        CRIT-07: Now requires 'rewards' key with pre-composed totals.
        'next_observations' is REQUIRED - the boundary bootstrap needs the
        successor of every timestep, and a missing key must fail loudly, not default.

        Args:
            episode: Dict with keys:
                - 'observations': [seq_len, obs_dim]
                - 'actions': [seq_len]
                - 'rewards': [seq_len] - DAC-composed total rewards
                - 'dones': [seq_len]
                - 'next_observations': [seq_len, obs_dim] - successor observations

        Raises:
            ValueError: If episode structure is invalid
        """
        if self._configured:
            _require_plain_episode(episode)
            if self.legality_mode != "unconstrained":
                raise HistoricalLegalityUnavailable("captured replay requires store_captured_episode with actual successor legality")
            assert self.action_dim is not None
            stage = self._unstaged_adapter()
            dones = episode.get("dones")
            if not isinstance(dones, torch.Tensor) or dones.dtype != torch.bool or dones.ndim != 1:
                raise ValueError("unconstrained episode requires bool[rows] dones")
            masks = torch.ones((*dones.shape, self.action_dim), dtype=torch.bool, device=dones.device)
            recorded = torch.ones_like(dones, dtype=torch.bool)
            self._store_captured_episode(episode, next_action_masks=masks, legality_recorded=recorded, collected_stage=stage)
            return
        seq_len = self._unconfigured_store_length(episode, prefix=ReplayPrefix(planning=False))
        # Move episode to correct device
        device = self._effective_replay_device
        episode_on_device: Episode = {key: tensor.detach().to(device).clone() for key, tensor in episode.items()}

        # Add episode
        self.episodes.append(episode_on_device)
        self.num_transitions += seq_len

        # MED-02: Evict oldest episodes if over capacity (O(1) popleft with deque)
        while self.num_transitions > self.capacity and len(self.episodes) > 0:
            oldest_episode = self.episodes.popleft()  # O(1) instead of O(n) pop(0)
            self.num_transitions -= len(oldest_episode["observations"])

    def _unconfigured_store_length(self, episode: Mapping[str, Any], *, prefix: ReplayPrefix) -> int:
        _require_plain_episode(episode)
        # Validate the unconfigured transport domain.
        episode_keys = set(episode)
        missing_keys = SEQUENTIAL_EPISODE_KEYS - episode_keys
        if missing_keys:
            raise ValueError(f"Missing required keys: {missing_keys}")
        unknown_keys = episode_keys - SEQUENTIAL_EPISODE_KEYS
        if unknown_keys:
            raise ValueError(f"Unknown episode keys: {unknown_keys}")

        # LOW-01: Validate episode has positive length
        seq_len = len(episode["observations"])
        if seq_len == 0:
            raise ValueError("Cannot store zero-length episode (no transitions)")

        # LOW-15: Validate tensor shapes for consistency
        for key, tensor in episode.items():
            if len(tensor) != seq_len:
                raise ValueError(f"Episode tensor length mismatch: observations has {seq_len} steps, but {key} has {len(tensor)} steps")

        # LOW-15: Validate tensor dimensionality
        if episode["observations"].ndim != 2:
            raise ValueError(f"observations must be 2D [seq_len, obs_dim], got shape {episode['observations'].shape}")
        if episode["observations"].dtype is not torch.float32:
            raise ValueError(f"observations must use dtype torch.float32, got {episode['observations'].dtype}")
        if episode["actions"].ndim != 1:
            raise ValueError(f"actions must be 1D [seq_len], got shape {episode['actions'].shape}")
        if episode["actions"].dtype is not torch.int64:
            raise ValueError(f"actions must use dtype torch.int64, got {episode['actions'].dtype}")
        if episode["rewards"].ndim != 1:
            raise ValueError(f"rewards must be 1D [seq_len], got shape {episode['rewards'].shape}")
        if episode["rewards"].dtype is not torch.float32:
            raise ValueError(f"rewards must use dtype torch.float32, got {episode['rewards'].dtype}")
        if episode["dones"].ndim != 1:
            raise ValueError(f"dones must be 1D [seq_len], got shape {episode['dones'].shape}")
        if episode["dones"].dtype is not torch.bool:
            raise ValueError(f"dones must use dtype torch.bool, got {episode['dones'].dtype}")
        if episode["next_observations"].ndim != 2:
            raise ValueError(f"next_observations must be 2D [seq_len, obs_dim], got shape {episode['next_observations'].shape}")
        if episode["next_observations"].dtype is not torch.float32:
            raise ValueError(f"next_observations must use dtype torch.float32, got {episode['next_observations'].dtype}")
        if episode["next_observations"].shape != episode["observations"].shape:
            raise ValueError(
                f"next_observations shape {tuple(episode['next_observations'].shape)} must equal "
                f"observations shape {tuple(episode['observations'].shape)}"
            )
        if self.episodes and episode["observations"].shape[1] != self.episodes[0]["observations"].shape[1]:
            raise ValueError(
                f"observations obs_dim ({episode['observations'].shape[1]}) != current buffer obs_dim "
                f"({self.episodes[0]['observations'].shape[1]})"
            )

        for field, tensor in episode.items():
            if tensor.dtype.is_floating_point:
                prefix.require(lambda: bool(torch.isfinite(tensor).all()), f"{field} must contain only finite values", (tensor,))

        return seq_len

    @replay_device_sample
    def sample_sequences(self, batch_size: int, seq_len: int, *, lineage: RNGOperation | None) -> dict[str, torch.Tensor]:
        """
        Sample a batch of sequential transitions.

        CRIT-07: Rewards are already composed by DAC before storage.
        MED-13: Removed dead intrinsic_weight parameter (always 1.0 post-DAC).

        Args:
            batch_size: Number of sequences to sample
            seq_len: Length of each sequence

        Returns:
            Dict with keys:
                - 'observations': [batch_size, seq_len, obs_dim]
                - 'actions': [batch_size, seq_len]
                - 'rewards': [batch_size, seq_len]
                - 'dones': [batch_size, seq_len]
                - 'next_observations': [batch_size, seq_len, obs_dim] - successors
                  ([:, -1] is the window-boundary bootstrap target)
                - 'mask': [batch_size, seq_len] bool - True for valid timesteps,
                          False after terminal (for post-terminal masking in loss)

        Raises:
            ValueError: If not enough data to sample
        """
        # Check if we have enough data
        if len(self.episodes) == 0:
            raise ValueError("Cannot sample: buffer is empty (not enough data)")

        self._check_sequence_counts(batch_size, seq_len)

        # Find episodes long enough for the requested sequence length
        candidates = self._eligible_episodes()
        if not candidates:
            raise ValueError("Cannot sample: no retained episode was collected in an eligible stage")
        valid_episodes = [ep for ep in candidates if len(ep["observations"]) >= seq_len]

        if not valid_episodes:
            # Provide detailed error message for debugging
            episode_lengths = [len(ep["observations"]) for ep in self.episodes]
            max_length = max(episode_lengths) if episode_lengths else 0
            raise ValueError(
                f"Cannot sample: no episodes long enough for seq_len={seq_len}. "
                f"Buffer has {len(self.episodes)} episodes with lengths: {episode_lengths[:10]}"
                f"{' (showing first 10)' if len(episode_lengths) > 10 else ''}. "
                f"Max episode length: {max_length}. "
                f"Hint: If this occurs in tests that don't intend to test training, "
                f"disable training with train_frequency=10000 or use the "
                f"non_training_recurrent_population fixture."
            )

        # Sample batch_size sequences
        sampled_sequences = []

        # LOW-14: Weight episode selection by length for uniform transition sampling
        # Without weighting, short episodes are oversampled relative to their contribution
        episode_lengths = [len(ep["observations"]) for ep in valid_episodes]

        for _ in range(batch_size):
            # Randomly select an episode weighted by length (uniform transition sampling)
            episode = random.choices(valid_episodes, weights=episode_lengths, k=1)[0]

            # Randomly select a starting position (ensuring we can get seq_len transitions)
            ep_len = episode["observations"].shape[0]
            max_start = ep_len - seq_len
            start_idx = random.randint(0, max_start)
            end_idx = start_idx + seq_len

            # Extract sequence
            sequence = {
                "observations": episode["observations"][start_idx:end_idx],
                "actions": episode["actions"][start_idx:end_idx],
                "rewards": episode["rewards"][start_idx:end_idx],  # CRIT-07: Use pre-composed rewards
                "dones": episode["dones"][start_idx:end_idx],
                "next_observations": episode["next_observations"][start_idx:end_idx],
            }

            # Create validity mask (P2.2: Post-terminal masking)
            # Mask is True up to and including terminal, False after
            dones_seq = episode["dones"][start_idx:end_idx]
            mask = torch.ones(seq_len, dtype=torch.bool, device=self._effective_replay_device)

            # Find first terminal in sequence
            terminal_positions = torch.nonzero(dones_seq, as_tuple=False)
            if terminal_positions.numel() > 0:
                terminal_idx = int(terminal_positions[0].item())
                # Mask out everything AFTER terminal (terminal itself is valid)
                if terminal_idx < seq_len - 1:
                    mask[terminal_idx + 1 :] = False

            sequence["mask"] = mask

            sampled_sequences.append(sequence)

        # Stack sequences into batch
        batch = {
            "observations": torch.stack([s["observations"] for s in sampled_sequences]),
            "actions": torch.stack([s["actions"] for s in sampled_sequences]),
            "rewards": torch.stack([s["rewards"] for s in sampled_sequences]),
            "dones": torch.stack([s["dones"] for s in sampled_sequences]),
            "next_observations": torch.stack([s["next_observations"] for s in sampled_sequences]),
            "mask": torch.stack([s["mask"] for s in sampled_sequences]),
        }

        return batch

    @replay_local(mutation=False, ordinary_serialization=False)
    def serialize(self) -> dict[str, Any]:
        """Serialize configured uniform or prioritized state, or the unconfigured row transport."""
        if self._configured:
            return self._serialize_current()
        return self._serialize_unconfigured()

    def _serialize_unconfigured(self) -> dict[str, Any]:
        """Row representation of the unconfigured buffer; it has no restore route."""
        if len(self.episodes) == 0:
            return {
                "replay_kind": SEQUENTIAL_REPLAY_BUFFER_KIND,
                "format_version": _UNCONFIGURED_FORMAT_VERSION,
                "capacity": self.capacity,
                "num_transitions": 0,
                "episodes": [],
            }

        serialized_episodes: list[dict[str, torch.Tensor | None]] = []
        for episode in self.episodes:
            serialized_episode: dict[str, torch.Tensor | None] = {
                "observations": episode["observations"].detach().cpu().clone(),
                "actions": episode["actions"].detach().cpu().clone(),
                "rewards": episode["rewards"].detach().cpu().clone(),
                "dones": episode["dones"].detach().cpu().clone(),
                "next_observations": episode["next_observations"].detach().cpu().clone(),
            }
            serialized_episodes.append(serialized_episode)

        return {
            "replay_kind": SEQUENTIAL_REPLAY_BUFFER_KIND,
            "format_version": _UNCONFIGURED_FORMAT_VERSION,
            "capacity": self.capacity,
            "num_transitions": self.num_transitions,
            "episodes": serialized_episodes,
        }

    @staticmethod
    def _require_int(value: object, field: str, *, minimum: int, maximum: int) -> int:
        if type(value) is not int:
            raise ValueError(f"Sequential checkpoint {field} must be an integer. Regenerate the checkpoint.")
        if not minimum <= value <= maximum:
            raise ValueError(f"Sequential checkpoint {field}={value} is outside [{minimum}, {maximum}]. Regenerate the checkpoint.")
        return value

    @staticmethod
    def _require_tensor(
        episode: Mapping[str, Any], field: str, *, dtype: torch.dtype, shape: tuple[int, ...], prefix: ReplayPrefix | None
    ) -> torch.Tensor:
        value = episode[field]
        if not isinstance(value, torch.Tensor):
            raise ValueError(
                f"Sequential checkpoint episode {field} must be a tensor; got {type(value).__name__}. Regenerate the checkpoint."
            )
        if value.dtype is not dtype:
            raise ValueError(f"Sequential checkpoint episode {field} dtype is {value.dtype}; expected {dtype}. Regenerate the checkpoint.")
        if tuple(value.shape) != shape:
            raise ValueError(
                f"Sequential checkpoint episode {field} shape is {tuple(value.shape)}; expected {shape}. Regenerate the checkpoint."
            )
        if dtype.is_floating_point:
            message = f"Sequential checkpoint episode {field} must contain only finite values. Regenerate the checkpoint."
            if prefix is not None:
                prefix.require(lambda: bool(torch.isfinite(value).all()), message, (value,))
            elif not bool(torch.isfinite(value).all()):
                raise ValueError(message)
        return value

    def _validated_transport(self, state: _ValidatedSequentialState, *, prefix: ReplayPrefix) -> Mapping[str, Any]:
        """Own the DTO's selected material without treating prior checks as authority."""
        if type(state) is not _ValidatedCapturedState:
            raise ValueError("Sequential materialization requires a concrete validated state")
        _require_plain_payload((state.capacity, state.num_transitions, state.episodes))
        if type(state.capacity) is not int or state.capacity != self.capacity or type(state.episodes) is not tuple:
            raise ValueError("Sequential materialization requires validated state with matching target capacity")
        prefix.values.append(state.episodes)
        if prefix.planning:
            episodes = [dict(episode) if isinstance(episode, Mapping) else episode for episode in state.episodes]
        else:
            episodes = [clone_transport(episode) for episode in state.episodes]
        _require_plain_payload((state.action_dim, state.legality_mode, state.next_episode_id, state.next_transition_id))
        policy = self._resolved_options(state.replay_options)
        if state.priority is not None:
            _require_priority_material(state.priority)
        transport = {
            "replay_kind": SEQUENTIAL_REPLAY_BUFFER_KIND,
            "format_version": SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION,
            "capacity": state.capacity,
            "num_transitions": state.num_transitions,
            "reward_layout": layout_record(state.reward_layout),
            "action_dim": state.action_dim,
            "legality_mode": state.legality_mode,
            "replay_options": policy.model_dump(),
            "next_episode_id": state.next_episode_id,
            "next_transition_id": state.next_transition_id,
            "episodes": episodes,
        }
        if state.priority is not None:
            if policy.type != "sequential_prioritized":
                raise ValueError("Sequential priority state requires prioritized replay_options")
            transport["format_version"] = SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION
            transport["priority_state"] = self._priority_payload(state.priority, policy)
        return transport

    def _materialize_serialized(self, state: _ValidatedSequentialState) -> _SequentialRestoreCandidate:
        if not isinstance(state, _ValidatedSequentialState) or state.capacity != self.capacity:
            raise ValueError("Sequential materialization requires validated state with matching target capacity")
        if not isinstance(state, _ValidatedCapturedState):
            raise ValueError("Sequential materialization requires validated replay state")
        self._check_captured_compatibility(state.action_dim, state.legality_mode, state.replay_options, state.priority)
        episodes: deque[Episode] = deque()
        for episode in state.episodes:
            episodes.append(self._own_fragment(episode, device=self._effective_replay_device))
        priority = self._restore_priority(state.priority)
        if priority is not None:
            assert state.replay_options.type == "sequential_prioritized"
            for domain in priority.domains:
                self._support(priority, domain.priorities, state.replay_options)
        return _PreparedSequenceState(
            state.num_transitions,
            episodes,
            self.capacity,
            self.device,
            True,
            state.action_dim,
            state.legality_mode,
            state.replay_options.model_copy(deep=True),
            state.next_episode_id,
            state.next_transition_id,
            priority,
        )

    def _prepare_serialized(
        self,
        state: Mapping[str, Any],
        *,
        expected_obs_dim: int | None,
    ) -> _SequentialRestoreCandidate:
        validated = self._validate_serialized(state, expected_obs_dim=expected_obs_dim, prefix=ReplayPrefix(planning=False))
        return self._materialize_serialized(validated)

    @replay_local(mutation=False, ordinary_serialization=False)
    def validate_serialized(self, state: Mapping[str, Any], *, expected_obs_dim: int | None) -> _ValidatedSequentialState:
        """Validate configured replay transport without installing it."""
        return self._validate_serialized(state, expected_obs_dim=expected_obs_dim, prefix=ReplayPrefix(planning=False))

    @replay_device_prepare
    def materialize_validated(self, state: _ValidatedSequentialState, *, lineage: RNGOperation | None) -> object:
        """Revalidate owned DTO bytes against the current destination before issuance."""
        owned = self._validated_transport(state, prefix=ReplayPrefix(planning=False))
        validated = self._validate_serialized(owned, expected_obs_dim=None, prefix=ReplayPrefix(planning=False))
        return self._materialize_serialized(validated)

    def prepare_serialized(self, state: Mapping[str, Any], *, expected_obs_dim: int | None, lineage: RNGOperation | None) -> PreparedReplay:
        """Reject obsolete transport before a preparation lease can retire a genuine handle."""
        self._wire_version(state)
        with self._device_operation(
            "prepare", lineage, "prepare_serialized", (state,), {"expected_obs_dim": expected_obs_dim, "lineage": lineage}, mutation=False
        ) as lease:
            return self._issue_replay(self._prepare_serialized(state, expected_obs_dim=expected_obs_dim), lease)

    def load_prepared(self, candidate: object, *, lineage: RNGOperation | None) -> None:
        """Install a fully validated, already materialized restore candidate."""
        with self._device_operation("install", lineage, "load_prepared", (candidate,), {}, mutation=False) as lease:
            material = self._installable_material(candidate)
            handle = cast(PreparedReplay, candidate)
            self._validate_replay(handle, lease)
            episodes = deque(self._own_fragment(episode, device=episode["observations"].device) for episode in material.episodes)
            policy = material.replay_options
            if policy is not None:
                policy = policy.model_copy(deep=True)
            priority = self._restore_priority(material.priority)

            def publish() -> None:
                self.num_transitions, self.episodes = material.num_transitions, episodes
                self._configured, self.action_dim, self.legality_mode = (
                    material.configured,
                    material.action_dim,
                    material.legality_mode,
                )
                self.replay_options = policy
                self.next_episode_id, self.next_transition_id = material.next_episode_id, material.next_transition_id
                self._priority = priority
                self._eligible_stages = None

            self._validate_replay(handle, lease)
            self._publish_replay(handle, publish)

    def _installable_material(self, candidate: object) -> _PreparedSequenceState:
        if type(candidate) is not PreparedReplay:
            raise ValueError("Prepared replay is foreign, fabricated or already consumed")
        material = self._prepared_payload(candidate)
        if self._replay_prepared[candidate][0] != self._replay_revision:
            raise ValueError("Prepared replay destination changed")
        if not isinstance(material, _PreparedSequenceState) or material.capacity != self.capacity or material.device != self.device:
            raise ValueError("Sequential installation requires a compatible prepared replay candidate")
        if self._configured and (
            not material.configured
            or material.action_dim != self.action_dim
            or material.legality_mode != self.legality_mode
            or material.replay_options != self.replay_options
        ):
            raise ValueError("prepared replay cannot downgrade or replace the target's configured geometry/options")
        if self._configured and (self._priority is None) != (material.priority is None):
            raise ValueError("prepared replay cannot replace uniform/prioritized identity; prepare against the intended target")
        if self._priority is not None and material.priority is not None and self._priority.config != material.priority.config:
            raise ValueError("prepared replay priority configuration/origin differs from target")
        return material

    def _replay_children(self, value: object) -> tuple[object, ...]:
        if isinstance(value, deque):
            return tuple(value)
        if isinstance(value, _PreparedSequenceState):
            return (value.episodes,)
        return super()._replay_children(value)

    def _device_plan(
        self, route: str, args: tuple[object, ...], kwargs: Mapping[str, object], *, admitted: bool
    ) -> tuple[torch.device | None, tuple[int, ...]]:
        # Ordinary installation consumes one authenticated handle. Unselected
        # staging records belong to preflight and cannot make this read touch a GPU.
        return super()._device_plan(
            route,
            args,
            kwargs,
            admitted=admitted and route not in ("load_prepared", "prepare_serialized", "materialize_validated"),
        )

    def _replay_inventory(
        self, route: str, args: tuple[object, ...], kwargs: Mapping[str, object]
    ) -> tuple[torch.device | None, tuple[object, ...]]:
        if route == "update_priorities":
            if self._priority is None:
                return None, ()
            try:
                _, sources = self._priority_update_inputs(*args, **kwargs)
            except TypeError, ValueError:
                # The public method reports argument errors under its mutation scope.
                return None, ()
            return None, sources
        _require_plain_payload(self.episodes)
        retained: tuple[object, ...] = (self.episodes,)
        if route == "serialize":
            return None, retained
        if route in ("store_episode", "store_captured_episode"):
            return self._store_inventory(route, args, kwargs)
        if route == "validate_serialized":
            if len(args) > 1 or set(kwargs) != ({"expected_obs_dim"} if args else {"state", "expected_obs_dim"}):
                return None, ()
            prefix = _ValidationPrefix(planning=True)
            wire = cast(Mapping[str, Any], self._replay_argument(args, kwargs, 0, "state"))
            try:
                self._validate_serialized(wire, expected_obs_dim=cast(int | None, kwargs["expected_obs_dim"]), prefix=prefix)
            except ValueError, _ReplayPrefixStopError:
                pass
            return None, tuple(prefix.values)
        if route in ("prepare_serialized", "materialize_validated"):
            return self._prepare_inventory(route, args, kwargs)
        if route == "load_prepared":
            try:
                selected_material = self._installable_material(self._replay_argument(args, kwargs, 0, "candidate"))
            except ValueError:
                return None, ()
            _require_plain_payload(selected_material.episodes)
            return None, (selected_material.episodes,)
        # The shared admitted plan adds every still-live authenticated payload.
        # Check them before its generic traversal can ask a foreign tensor for device metadata.
        for material in (
            *(record[2] for record in self._replay_prepared.values()),
            *(record.payload for record in self._replay_native_data.values()),
        ):
            if type(material) is not _PreparedSequenceState:
                raise ValueError("recurrent replay requires concrete staged sequence material")
            _require_plain_payload(material.episodes)
        if route in ("sample_sequences", "sample_batch"):
            return self._sequence_sample_inventory(route, args, kwargs)
        if route == "stage_native_restore":
            state = self._replay_argument(args, kwargs, 0, "state")
            _require_plain_payload(state)
            return self.device, (state, *retained)
        if route in ("install_native_restore", "preflight"):
            # Shared admitted planning also enumerates every retained staged payload.
            return None, retained
        raise ValueError("Unsupported sequential replay device route")

    def _prepare_inventory(
        self, route: str, args: tuple[object, ...], kwargs: Mapping[str, object]
    ) -> tuple[torch.device | None, tuple[object, ...]]:
        field = "state"
        keywords = {"lineage"}
        if route != "materialize_validated":
            keywords.add("expected_obs_dim")
        if len(args) > 1 or set(kwargs) != (keywords if args else keywords | {field}):
            return None, ()
        value = self._replay_argument(args, kwargs, 0, field)
        width = cast(int | None, kwargs.get("expected_obs_dim"))
        prefix = _ValidationPrefix(planning=True)
        target: torch.device | None = None
        try:
            if route == "materialize_validated":
                value = self._validated_transport(cast(_ValidatedSequentialState, value), prefix=prefix)
            validated = self._validate_serialized(cast(Mapping[str, Any], value), expected_obs_dim=width, prefix=prefix)
            if validated.episodes:
                # Materialization clones every active row onto the destination.
                target = self.device
        except ValueError, _ReplayPrefixStopError:
            pass
        return target, tuple(prefix.values)

    @staticmethod
    def _check_sequence_counts(batch_size: int, seq_len: int) -> None:
        for count in (batch_size, seq_len):
            if not any(type(count) is allowed for allowed in _SEQUENCE_INTEGER_TYPES):
                raise ValueError("sequence counts must be concrete integers")
        if batch_size <= 0 or seq_len < 0:
            raise ValueError("sequence sampling needs a positive batch size and nonnegative sequence length")

    def _sequence_sample_inventory(
        self, route: str, args: tuple[object, ...], kwargs: Mapping[str, object]
    ) -> tuple[torch.device | None, tuple[object, ...]]:
        signatures = {"sample_batch": ("request",), "sample_sequences": ("batch_size", "seq_len")}
        names = signatures[route]
        if len(args) > len(names) or set(kwargs) != {"lineage", *names[len(args) :]}:
            return None, ()
        if route == "sample_sequences":
            size = cast(int, self._replay_argument(args, kwargs, 0, "batch_size"))
            length = cast(int, self._replay_argument(args, kwargs, 1, "seq_len"))
            try:
                self._check_sequence_counts(size, length)
            except ValueError:
                return None, ()
            eligible = [episode for episode in self._eligible_episodes() if len(episode["observations"]) >= length]
            if not eligible:
                return None, ()
            return self.device, tuple(episode[key] for episode in eligible for key in sorted(SEQUENTIAL_EPISODE_KEYS))

        request = cast(SequentialReplayRequest, self._replay_argument(args, kwargs, 0, "request"))
        try:
            ready = self._readiness(request)
        except ValueError:
            return None, ()
        if not ready.ready:
            return None, ()
        candidates, _ = self._sampleable(self._eligible_episodes(), request)
        state = self._priority
        if state is None:
            return self.device, tuple(candidates)
        _require_priority_material(state)
        lengths = {domain.sequence_length for domain in state.domains}
        _, population = self._sampleable(self.episodes, request)  # Priorities cover every window, eligible or not.
        exhausted = request.sequence_length not in lengths and population > _MAX_ID - state.next_unit_id
        lengths.add(request.sequence_length)
        if exhausted:
            # A new domain needs one new handle for every window. Refresh reads
            # the endpoint ids in ascending length order before detecting exhaustion.
            lengths = {length for length in lengths if length <= request.sequence_length}
        # The shortest domain includes every episode touched by any of the refreshes.
        shortest = min(lengths)
        ids = tuple(
            episode["transition_ids"]
            for episode in self.episodes
            if request.policy.sequence_mode == "adaptive_prefix" or len(episode["actions"]) >= shortest
        )
        if exhausted:
            return None, ids
        return self.device, (*candidates, *ids)

    def _store_inventory(
        self, route: str, args: tuple[object, ...], kwargs: Mapping[str, object]
    ) -> tuple[torch.device | None, tuple[object, ...]]:
        keys = {"episode"}
        if route != "store_episode":
            keys.update(("next_action_masks", "legality_recorded", "collected_stage"))
        if len(args) > 1 or (args and "episode" in kwargs) or set(kwargs) - keys or set(kwargs) | ({"episode"} if args else set()) != keys:
            return None, ()  # Python refuses the call before entering the producer body.
        episode = cast(Episode, self._replay_argument(args, kwargs, 0, "episode"))
        masks = cast(torch.Tensor, kwargs.get("next_action_masks"))
        recorded = cast(torch.Tensor, kwargs.get("legality_recorded"))
        prefix = ReplayPrefix(planning=True)
        try:
            if route == "store_episode" and not self._configured:
                self._unconfigured_store_length(episode, prefix=prefix)
                return self.device, (episode,)
            _require_plain_episode(episode)
            _require_plain_payload((masks, recorded))
            policy, action_dim = self._configuration()
            if route != "store_episode":
                self._admitted_stage(kwargs["collected_stage"])
            adapter = route == "store_episode"
            if adapter:
                if self.legality_mode != "unconstrained":
                    return None, ()
                dones = episode.get("dones")
                if not isinstance(dones, torch.Tensor) or dones.dtype != torch.bool or dones.ndim != 1:
                    return None, ()
                prefix.values.append(dones)  # The adapter allocates its flags and masks here.
            rows = self._captured_rows(
                episode,
                masks,
                recorded,
                action_dim=action_dim,
                legality_mode=self.legality_mode,
                expected_obs_dim=self._observation_width(),
                prefix=prefix,
                adapter=adapter,
                restoring=False,
            )
            count = len(rows["actions"])
            if self.next_episode_id >= _MAX_ID or self.next_transition_id + count > _MAX_ID:
                return None, tuple(prefix.values)
        except ValueError, TypeError, KeyError, AttributeError, OverflowError:
            # The real body owns the validation error. Protect only already reached value operations.
            return None, tuple(prefix.values)
        affected: list[object] = [rows]
        excess = max(0, self.num_transitions + count - self.capacity)
        for previous in self.episodes:
            length = len(previous["actions"])
            if excess > 0:
                if policy.retention_mode == "whole_episode" or excess >= length:
                    excess = max(0, excess - length)
                    continue
                affected.append(previous)  # The remaining tail clones every tensor.
                length -= excess
                excess = 0
            if self._priority is not None and any(
                policy.sequence_mode != "fixed_full" or domain.sequence_length <= length for domain in self._priority.domains
            ):
                affected.append(previous["transition_ids"])
        return self.device, (*prefix.values, *affected)

    def stage_native_restore(
        self,
        state: Mapping[str, Any],
        *,
        expected_obs_dim: int,
        parent_plan: object,
        lineage: RNGOperation | None,
    ) -> StagedReplayData:
        """Own complete current sequence storage without publication permission."""
        from townlet.population.vectorized import validate_native_population_data

        validate_native_population_data(plan=parent_plan, owner=self)
        with self._device_operation(
            "prepare", lineage, "stage_native_restore", (state,), {"expected_obs_dim": expected_obs_dim}, mutation=False
        ):
            validate_native_population_data(plan=parent_plan, owner=self)
            self._configuration()
            if self._priority is None:
                version = SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION
            else:
                version = SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION
            if not isinstance(state, Mapping) or type(state.get("format_version")) is not int or state["format_version"] != version:
                raise ValueError("Native sequence restore requires the receiving owner's current uniform/prioritized format")
            material = self._prepare_serialized(state, expected_obs_dim=expected_obs_dim)
            if not isinstance(material, _PreparedSequenceState):
                raise ValueError("Native sequence restore requires complete prepared sequence storage")
            data = self._issue_native_replay_data(material, parent_plan=parent_plan)
        return data

    def install_native_restore(
        self,
        data: StagedReplayData,
        *,
        parent_plan: object,
        attempt: object,
        restored: object,
        lineage: RNGOperation | None,
    ) -> None:
        """Publish staged sequence storage only inside the genuine C finalizer."""
        from townlet.environment.restore_attempt import validate_restore_finalizer

        with self._owner_operation(mutation=False):
            self._native_replay_payload(data, parent_plan=parent_plan)
            validate_restore_finalizer(attempt=attempt, owner=self, restored=restored)
        with self._device_operation("install", lineage, "install_native_restore", (data,), {}, mutation=False):
            material = self._native_replay_payload(data, parent_plan=parent_plan)
            validate_restore_finalizer(attempt=attempt, owner=self, restored=restored)
            if not isinstance(material, _PreparedSequenceState) or material.capacity != self.capacity or material.device != self.device:
                raise ValueError("Native sequence installation requires compatible staged storage")
            if (
                not self._configured
                or not material.configured
                or material.action_dim != self.action_dim
                or material.legality_mode != self.legality_mode
                or material.replay_options != self.replay_options
                or (self._priority is None) != (material.priority is None)
            ):
                raise ValueError("Native sequence receiving configuration changed after staging")
            if self._priority is not None and material.priority is not None and self._priority.config != material.priority.config:
                raise ValueError("Native sequence receiving priority configuration changed after staging")

            def publish() -> None:
                self.num_transitions, self.episodes = material.num_transitions, material.episodes
                self._configured, self.action_dim, self.legality_mode = material.configured, material.action_dim, material.legality_mode
                self.replay_options = material.replay_options
                self.next_episode_id, self.next_transition_id = material.next_episode_id, material.next_transition_id
                self._priority = material.priority
                self._eligible_stages = None

            self._publish_native_replay_data(data, publish)

    def load_from_serialized(self, state: Mapping[str, Any], *, lineage: RNGOperation | None) -> None:
        """Restore only after the complete exact-current artifact validates."""
        with process_rng_domain().hold_restore_membership(lineage=lineage):
            self.load_prepared(self.prepare_serialized(state, expected_obs_dim=None, lineage=lineage), lineage=lineage)

    def initialize_from_uniform_replay(self, source: SequentialReplayBuffer, *, lineage: RNGOperation | None) -> None:
        """Initialize prioritized storage from an owned snapshot of a live configured uniform buffer."""
        if not isinstance(source, SequentialReplayBuffer):
            raise ValueError("Sequence priority initialization requires a live uniform replay owner")
        with process_rng_domain().hold_restore_membership(lineage=lineage):
            wire = source.serialize()
            if wire.get("format_version") != SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION:
                raise ValueError("Sequence priority initialization requires a configured uniform replay owner")
            captured = source.validate_serialized(wire, expected_obs_dim=None)
            if not isinstance(captured, _ValidatedCapturedState) or captured.priority is not None:
                raise ValueError("Sequence priority initialization requires current uniform rows")
            policy, _ = self._configuration()
            source_policy = captured.replay_options
            if (source_policy.retention_mode, source_policy.sequence_mode, source_policy.objective) != (
                policy.retention_mode,
                policy.sequence_mode,
                policy.objective,
            ):
                raise ValueError("Uniform source sequence retention, window, and objective must match the prioritized learner")
            initialized = replace(captured, replay_options=policy, priority=self._priority_for_uniform_owner(captured.episodes))
            prepared = self.materialize_validated(initialized, lineage=lineage)
            self.load_prepared(prepared, lineage=lineage)

    @replay_read
    def _priority_for_uniform_owner(self, episodes: Sequence[Episode]) -> _PriorityState:
        if self._priority is None:
            raise ValueError("Sequence priority initialization requires a configured prioritized destination")
        return replace(
            self._priority,
            rng=self._clone_rng(self._priority.rng),
            max_priority=_INITIAL_PRIORITY,
            floor_lowered=False,
            remapped=False,
            starts={episode["episode_id"]: _INITIAL_PRIORITY for episode in episodes},
            domains=(),
            initialization={"kind": "current_uniform_owner"},
        )

    @staticmethod
    def _resolved_options(value: object) -> SequentialReplayPolicy:
        variant = type(value)
        objective_variant: type[object] | None = None
        if variant is SequentialUniformReplayPolicy or variant is SequentialPrioritizedReplayPolicy:
            raw = object.__getattribute__(value, "__dict__")
            if type(raw) is not dict or any(type(key) is not str for key in raw):
                raise ValueError("replay_options require plain string mapping keys")
            payload = raw.copy()
            objective = payload.get("sequence_objective")
            objective_variant = type(objective)
            if type(objective) is WindowMeanPriority or type(objective) is AnchorTransitionPriority:
                payload["sequence_objective"] = object.__getattribute__(objective, "__dict__")
            value = payload
        policy = _parse_options(value)
        if objective_variant is not None and (type(policy) is not variant or type(policy.sequence_objective) is not objective_variant):
            raise ValueError("replay_options tags must match their concrete variants")
        return policy

    @classmethod
    def for_replay(
        cls,
        capacity: int,
        device: torch.device,
        *,
        options: SequentialUniformReplayPolicy,
        action_dim: int,
        legality_mode: str,
        reward_layout: RewardLayout | None = None,
    ) -> SequentialReplayBuffer:
        policy = cls._resolved_options(options)
        if policy.type != "sequential_uniform":
            raise ValueError("Uniform sequence storage requires sequential_uniform replay_options")
        return cls._for_configured(
            capacity, device, policy=policy, action_dim=action_dim, legality_mode=legality_mode, reward_layout=reward_layout
        )

    @classmethod
    def _for_configured(
        cls,
        capacity: int,
        device: torch.device,
        *,
        policy: SequentialReplayPolicy,
        action_dim: int,
        legality_mode: str,
        reward_layout: RewardLayout | None,
    ) -> SequentialReplayBuffer:
        if type(capacity) is not int or type(action_dim) is not int:
            raise ValueError("qualified capacity and action_dim must be exact integers")
        cls._require_int(capacity, "capacity", minimum=1, maximum=_MAX_ID)
        cls._require_int(action_dim, "action_dim", minimum=1, maximum=_MAX_ID)
        if type(legality_mode) is not str or legality_mode not in ("captured", "unconstrained"):
            raise ValueError("qualified legality_mode must be captured or explicitly unconstrained")
        result = cls(capacity, device, reward_layout=reward_layout)
        result._configured, result.action_dim, result.legality_mode = True, action_dim, legality_mode
        result.replay_options = policy
        return result

    @staticmethod
    def _unit_interval(value: object, field: str) -> float:
        if not any(type(value) is allowed for allowed in _PRIORITY_NUMBER_TYPES):
            raise ValueError(f"priority {field} must be a finite number in [0,1]")
        try:
            result = float(cast(SupportsFloat, value))
        except OverflowError as error:
            raise ValueError(f"priority {field} must be a finite number in [0,1]") from error
        if not math.isfinite(result) or not 0 <= result <= 1:
            raise ValueError(f"priority {field} must be a finite number in [0,1]")
        return result

    @classmethod
    def _priority_int(cls, value: object, field: str, *, minimum: int) -> int:
        if type(value) is not int:
            raise ValueError(f"priority {field} requires an exact integer")
        return cls._require_int(value, field, minimum=minimum, maximum=_MAX_ID)

    @staticmethod
    def _effective_beta(config: _PriorityConfig, tick: int) -> float:
        if not config.beta_annealing:
            return config.beta_initial
        return config.beta_initial + (1.0 - config.beta_initial) * min(tick / config.beta_episode_horizon, 1.0)

    @classmethod
    def _encode_rng_value(cls, value: Any) -> Any:
        if isinstance(value, np.ndarray):
            if value.dtype not in (np.dtype("uint32"), np.dtype("uint64")):
                raise ValueError("portable RNG codec requires uint32/uint64 arrays")
            return {"ndarray_dtype": value.dtype.name, "shape": list(value.shape), "values": value.reshape(-1).tolist()}
        if isinstance(value, Mapping):
            if any(type(key) is not str for key in value):
                raise ValueError("portable RNG codec requires string mapping keys")
            return {key: cls._encode_rng_value(item) for key, item in value.items()}
        if type(value) is str:
            return value
        if type(value) is int or isinstance(value, np.unsignedinteger):
            return int(value)
        raise ValueError("portable RNG codec contains an unsupported state value")

    @classmethod
    def _decode_rng_value(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            if any(type(key) is not str for key in value):
                raise ValueError("portable RNG state requires string keys")
            if set(value) & {"ndarray_dtype", "shape", "values"}:
                if set(value) != {"ndarray_dtype", "shape", "values"}:
                    raise ValueError("portable RNG array record key set mismatch")
                dtype, shape, values = value["ndarray_dtype"], value["shape"], value["values"]
                if type(dtype) is not str or dtype not in ("uint32", "uint64"):
                    raise ValueError("portable RNG array dtype must be uint32/uint64")
                if not isinstance(shape, list) or any(type(size) is not int or size < 0 for size in shape):
                    raise ValueError("portable RNG array shape requires nonnegative exact integers")
                maximum = 2 ** (32 if dtype == "uint32" else 64) - 1
                if not isinstance(values, list) or math.prod(shape) != len(values):
                    raise ValueError("portable RNG array shape and values disagree")
                if any(type(item) is not int or not 0 <= item <= maximum for item in values):
                    raise ValueError("portable RNG array values are outside their unsigned range")
                try:
                    return np.asarray(values, dtype=dtype).reshape(shape)
                except (ValueError, OverflowError) as error:
                    raise ValueError("portable RNG array shape is not representable") from error
            return {key: cls._decode_rng_value(item) for key, item in value.items()}
        if type(value) in (int, str):
            return value
        raise ValueError("portable RNG state requires integer/string leaves or exact array records")

    @classmethod
    def _encode_rng(cls, rng: np.random.Generator) -> dict[str, Any]:
        if type(rng) is not np.random.Generator or not any(type(rng.bit_generator) is family for family in _RNG_FAMILIES.values()):
            raise ValueError("priority RNG requires an explicit Generator with a supported portable codec family")
        return {"bit_generator": type(rng.bit_generator).__name__, "state": cls._encode_rng_value(rng.bit_generator.state)}

    @classmethod
    def _decode_rng(cls, payload: object) -> np.random.Generator:
        if not isinstance(payload, Mapping) or set(payload) != {"bit_generator", "state"}:
            raise ValueError("portable RNG codec requires exact bit_generator/state keys")
        family = payload["bit_generator"]
        if type(family) is not str or family not in _RNG_FAMILIES:
            raise ValueError("portable RNG codec has an unsupported bit_generator family")
        decoded = cls._decode_rng_value(payload["state"])
        if not isinstance(decoded, dict) or decoded.get("bit_generator") != family:
            raise ValueError("portable RNG codec family and complete state disagree")
        # Zero is scratch construction only. Every public state component is
        # replaced and checked before this object can draw or become active.
        generator = _RNG_FAMILIES[family](0)
        cls._rng_layout(decoded, generator.state)
        if family in ("PCG64", "PCG64DXSM"):
            state = decoded["state"]
            if not 0 <= state["state"] < 2**128 or not 0 <= state["inc"] < 2**128:
                raise ValueError("portable RNG PCG state/inc are outside their canonical 128-bit ranges")
        if "has_uint32" in decoded and (decoded["has_uint32"] not in (0, 1) or not 0 <= decoded["uinteger"] < 2**32):
            raise ValueError("portable RNG cached uint32 fields are outside their canonical ranges")
        if family == "MT19937" and not 0 <= decoded["state"]["pos"] <= 624:
            raise ValueError("portable RNG MT19937 position is outside [0,624]")
        if family == "Philox" and not 0 <= decoded["buffer_pos"] <= 4:
            raise ValueError("portable RNG Philox buffer_pos is outside [0,4]")
        try:
            generator.state = decoded
        except (TypeError, ValueError, KeyError, IndexError, OverflowError) as error:
            raise ValueError("portable RNG codec state is invalid for its selected family") from error
        result = np.random.Generator(generator)
        if cls._encode_rng(result) != payload:
            raise ValueError("portable RNG codec state failed exact canonical roundtrip")
        return result

    @classmethod
    def _rng_layout(cls, value: Any, template: Any) -> None:
        """Check the chosen public family's complete key/shape/type schema."""
        if isinstance(template, Mapping):
            if not isinstance(value, Mapping) or set(value) != set(template):
                raise ValueError("portable RNG state key set differs from its concrete family")
            for key in template:
                cls._rng_layout(value[key], template[key])
        elif isinstance(template, np.ndarray):
            if not isinstance(value, np.ndarray) or value.dtype != template.dtype or value.shape != template.shape:
                raise ValueError("portable RNG state array shape/dtype differs from its concrete family")
        elif type(template) is str:
            if type(value) is not str or value != template:
                raise ValueError("portable RNG state family marker is contradictory")
        elif type(value) is not int or value < 0:
            raise ValueError("portable RNG scalar state requires nonnegative exact integers")

    @classmethod
    def _clone_rng(cls, rng: np.random.Generator) -> np.random.Generator:
        return cls._decode_rng(cls._encode_rng(rng))

    @classmethod
    def for_prioritized_replay(
        cls,
        capacity: int,
        device: torch.device,
        *,
        options: SequentialPrioritizedReplayPolicy,
        action_dim: int,
        legality_mode: str,
        alpha: float,
        beta: float,
        beta_annealing: bool,
        beta_episode_horizon: int,
        completed_episodes: int,
        rng: np.random.Generator,
        origin: str,
        reward_layout: RewardLayout | None = None,
    ) -> SequentialReplayBuffer:
        """Construct explicitly configured PER without selecting a seed or clock."""
        alpha_value, beta_value = cls._unit_interval(alpha, "alpha"), cls._unit_interval(beta, "beta_initial")
        if type(beta_annealing) is not bool:
            raise ValueError("priority beta_annealing requires an exact bool")
        horizon = cls._priority_int(beta_episode_horizon, "beta_episode_horizon", minimum=1)
        tick = cls._priority_int(completed_episodes, "completed_episodes", minimum=0)
        if type(origin) is not str or not origin.strip():
            raise ValueError("priority origin requires a nonempty exact string")
        config = _PriorityConfig(alpha_value, beta_value, beta_annealing, horizon, origin)
        owned_rng = cls._clone_rng(rng)
        policy = cls._resolved_options(options)
        if policy.type != "sequential_prioritized":
            raise ValueError("Prioritized sequence storage requires sequential_prioritized replay_options")
        result = cls._for_configured(
            capacity, device, policy=policy, action_dim=action_dim, legality_mode=legality_mode, reward_layout=reward_layout
        )
        result._priority = _PriorityState(
            config,
            cls._effective_beta(config, tick),
            tick,
            owned_rng,
            _INITIAL_PRIORITY,
            False,
            False,
            {},
            0,
            (),
            {"kind": "explicit_factory"},
        )
        return result

    @replay_mutation
    def set_completed_episodes(self, completed_episodes: int) -> None:
        """Advance the PER beta clock: completed batch episodes, independent of optimizer opportunities."""
        state = self._priority
        if state is None:
            raise ValueError("set_completed_episodes requires explicitly prioritized sequence replay")
        tick = self._priority_int(completed_episodes, "completed_episodes", minimum=0)
        if tick < state.completed_episodes:
            raise ValueError("priority episode clock cannot rewind; restore a recorded checkpoint explicitly")
        updated = replace(state, completed_episodes=tick, beta=self._effective_beta(state.config, tick))
        self._priority = updated

    @staticmethod
    def _windows(episodes: Any, length: int, sequence_mode: str) -> list[tuple[Episode, int, int]]:
        windows = []
        for episode in episodes:
            for endpoint in range(len(episode["actions"])):
                if sequence_mode == "fixed_full" and endpoint + 1 < length:
                    continue
                windows.append((episode, max(0, endpoint + 1 - length), endpoint + 1))
        return windows

    @staticmethod
    def _window_key(window: tuple[Episode, int, int]) -> tuple[int, int, int]:
        episode, start, end = window
        return episode["episode_id"], int(episode["transition_ids"][start]), int(episode["transition_ids"][end - 1])

    @staticmethod
    def _owned_domain(length: int, keys: tuple[tuple[int, int, int], ...], ids: tuple[int, ...], priorities: np.ndarray) -> _PriorityDomain:
        owned = priorities.copy()
        owned.setflags(write=False)
        return _PriorityDomain(length, keys, ids, owned)

    def _support(self, state: _PriorityState, priorities: np.ndarray, policy: SequentialPrioritizedReplayPolicy) -> None:
        """Check support with a real disposable draw, preserving ambient and live RNG.

        Owner-local callers keep their persistent generator and owner exclusion;
        this scratch work neither admits publication nor heals common poison.
        """
        if priorities.size:
            per_sampling.sample_units(
                priorities,
                alpha=state.config.alpha,
                beta=0.0,
                batch_size=1,
                mode=policy.sampling_mode,
                rng=self._clone_rng(state.rng),
            )

    def _refresh_priority(
        self, state: _PriorityState, episodes: Any, lengths: tuple[int, ...], policy: SequentialPrioritizedReplayPolicy
    ) -> _PriorityState:
        """Give every window of the retained episodes a priority in each known length.

        A window enters a length late when that length is first drawn, or when eviction shortens its context.
        It then starts at the running maximum. Once a stage change has moved priorities it starts at its own
        episode's value, so that a rule reaches it whether or not it had been drawn.
        """
        starts = {}
        for episode in episodes:
            number = episode["episode_id"]
            if number in state.starts:
                starts[number] = state.starts[number]
            else:
                starts[number] = state.max_priority
        maximum = state.max_priority
        previous = {domain.sequence_length: domain for domain in state.domains}
        counter, domains = state.next_unit_id, []
        for length in sorted(set(previous) | set(lengths)):
            old = previous.get(length)
            retained = {}
            if old is not None:
                retained = dict(zip(old.window_keys, zip(old.unit_ids, old.priorities, strict=True), strict=True))
            keys = tuple(self._window_key(window) for window in self._windows(episodes, length, policy.sequence_mode))
            ids, priorities = [], []
            for key in keys:
                if key in retained:
                    handle, priority = retained[key]
                else:
                    if counter >= _MAX_ID:
                        raise ValueError("priority stable unit identity range exhausted before admission")
                    handle, priority = counter, state.max_priority
                    if state.remapped:
                        priority = starts[key[0]]
                        maximum = max(maximum, priority)
                    counter += 1
                ids.append(handle)
                priorities.append(priority)
            if old is not None and keys == old.window_keys:
                domain = old
            else:
                domain = self._owned_domain(length, keys, tuple(ids), np.asarray(priorities, dtype=np.float64))
                self._support(state, domain.priorities, policy)
            domains.append(domain)
        return replace(state, domains=tuple(domains), next_unit_id=counter, starts=starts, max_priority=maximum)

    def _empty_priority(self) -> _PriorityState | None:
        if self._priority is None:
            return None
        domains = tuple(self._owned_domain(item.sequence_length, (), (), np.empty(0, dtype=np.float64)) for item in self._priority.domains)
        return replace(self._priority, domains=domains, starts={}, rng=self._clone_rng(self._priority.rng))

    def _check_captured_compatibility(
        self, action_dim: int, legality_mode: str, policy: SequentialReplayPolicy, priority: _PriorityState | None
    ) -> None:
        if self._configured and (action_dim != self.action_dim or legality_mode != self.legality_mode or policy != self.replay_options):
            raise ValueError("Sequential checkpoint action/legality/replay_options differ from configured storage")
        if self._configured and (priority is None) != (self._priority is None):
            raise ValueError("Sequential checkpoint priority policy differs from configured storage")
        if priority is not None and self._priority is not None and priority.config != self._priority.config:
            raise ValueError("priority immutable configuration/origin differs from configured target")

    def _restore_priority(self, recorded: _PriorityState | None) -> _PriorityState | None:
        if recorded is not None:
            domains = tuple(
                self._owned_domain(item.sequence_length, item.window_keys, item.unit_ids, item.priorities) for item in recorded.domains
            )
            return replace(
                recorded,
                domains=domains,
                starts=dict(recorded.starts),
                rng=self._clone_rng(recorded.rng),
                initialization=dict(recorded.initialization),
            )
        return None

    @property
    @replay_read
    def retained_transitions(self) -> int:
        if self._configured:
            return self.num_transitions
        return 0

    @property
    @replay_read
    def legacy_transport_transitions(self) -> int:
        if self._configured:
            return 0
        return self.num_transitions

    def _configuration(self) -> tuple[SequentialReplayPolicy, int]:
        if not self._configured or self.replay_options is None or self.action_dim is None:
            raise HistoricalLegalityUnavailable(
                "qualified sequence replay needs for_replay with resolved options and declared action_dim; legacy transport has no masks"
            )
        if (type(self.replay_options) is not SequentialUniformReplayPolicy or self._priority is not None) and (
            type(self.replay_options) is not SequentialPrioritizedReplayPolicy or self._priority is None
        ):
            raise ValueError("Sequential priority state disagrees with the configured replay policy")
        return self.replay_options, self.action_dim

    def _observation_width(self) -> int | None:
        if self.episodes:
            return int(self.episodes[0]["observations"].shape[1])
        return None

    @staticmethod
    def _own_fragment(episode: Episode, *, device: torch.device) -> Episode:
        result: Episode = {}
        for key, value in episode.items():
            if isinstance(value, torch.Tensor):
                result[key] = value.detach().to(device).clone()
            else:
                result[key] = clone_transport(value)
        return result

    @property
    def _captured_fields(self) -> frozenset[str]:
        if self.reward_layout is None:
            return SEQUENTIAL_EPISODE_KEYS
        return SEQUENTIAL_EPISODE_KEYS | {"reward_evidence"}

    def _captured_rows(
        self,
        episode: Mapping[str, Any],
        masks: torch.Tensor,
        recorded: torch.Tensor,
        *,
        action_dim: int,
        legality_mode: str,
        expected_obs_dim: int | None,
        prefix: ReplayPrefix,
        adapter: bool,
        restoring: bool,
    ) -> Episode:
        if not isinstance(episode, Mapping) or set(episode) != self._captured_fields:
            raise ValueError("captured episode requires exactly the transition row fields")
        observations = episode["observations"]
        if not isinstance(observations, torch.Tensor) or observations.ndim != 2:
            raise ValueError("captured observations must be float32 [rows, obs_dim]")
        count, width = observations.shape
        if count < 1 or width < 1:
            raise ValueError("captured episodes require positive real row count and observation width")
        if expected_obs_dim is not None and width != expected_obs_dim:
            raise ValueError("captured observation width differs from configured/current replay geometry")
        rows: Episode = {}
        for name in sorted(SEQUENTIAL_EPISODE_KEYS):
            shape: tuple[int, ...] = (count,)
            dtype = torch.float32
            if name in ("observations", "next_observations"):
                shape = (count, width)
            elif name == "actions":
                dtype = torch.int64
            elif name == "dones":
                dtype = torch.bool
            value = self._require_tensor(episode, name, dtype=dtype, shape=shape, prefix=prefix)
            if value.device != observations.device:
                raise ValueError("captured row tensors must have one device")
            rows[name] = value
        if self.reward_layout is not None:
            evidence = episode["reward_evidence"]
            require_evidence(self.reward_layout, evidence, rows["rewards"], prefix=prefix if restoring else None)
            rows["reward_evidence"] = prefix.tensor(evidence)
        actions, dones = rows["actions"], rows["dones"]
        prefix.require(
            lambda: not bool(((actions < 0) | (actions >= action_dim)).any()),
            "captured actions are outside the declared action vocabulary",
            (actions,),
        )
        prefix.require(lambda: not bool(dones[:-1].any()), "captured real episode rows cannot continue after a terminal", (dones,))
        if adapter and prefix.planning:
            # The adapter makes all-true masks and flags on the validated dones device.
            return rows
        prefix.masks(masks, dones, action_dim=action_dim)
        if not isinstance(recorded, torch.Tensor) or recorded.dtype != torch.bool or recorded.shape != (count,):
            raise ValueError("legality_recorded must be bool[real_rows]")
        if recorded.device != observations.device:
            raise HistoricalLegalityUnavailable("every captured real successor needs owned recorded legality on its row device")
        prefix.values.append(recorded)
        if (not prefix.planning or (isinstance(prefix, _ValidationPrefix) and recorded.device.type == "cpu")) and not bool(recorded.all()):
            raise HistoricalLegalityUnavailable("every captured real successor needs owned recorded legality on its row device")
        if legality_mode == "unconstrained":
            prefix.require(lambda: bool(masks.all()), "explicit unconstrained replay declares every action legal", (masks,))
        rows["next_action_masks"], rows["legality_recorded"] = masks, recorded
        return rows

    @replay_local(mutation=True, ordinary_serialization=False)
    def store_captured_episode(
        self, episode: Mapping[str, Any], *, next_action_masks: torch.Tensor, legality_recorded: torch.Tensor, collected_stage: int
    ) -> None:
        """Store captured successor legality and the collection stage with rows from a plain mapping or its read-only view."""
        self._store_captured_episode(
            episode, next_action_masks=next_action_masks, legality_recorded=legality_recorded, collected_stage=collected_stage
        )

    def _store_captured_episode(
        self, episode: Mapping[str, Any], *, next_action_masks: torch.Tensor, legality_recorded: torch.Tensor, collected_stage: int
    ) -> None:
        _require_plain_episode(episode)
        _require_plain_payload((next_action_masks, legality_recorded))
        stage = self._admitted_stage(collected_stage)
        policy, action_dim = self._configuration()
        width = self._observation_width()
        rows = self._captured_rows(
            episode,
            next_action_masks,
            legality_recorded,
            action_dim=action_dim,
            legality_mode=self.legality_mode,
            expected_obs_dim=width,
            prefix=ReplayPrefix(planning=False),
            adapter=False,
            restoring=False,
        )
        count = len(rows["actions"])
        if self.next_episode_id >= _MAX_ID or self.next_transition_id + count > _MAX_ID:
            raise ValueError("qualified replay stable identity range exhausted before admission")
        device = self._effective_replay_device
        owned = self._own_fragment(rows, device=device)
        owned.update(
            episode_id=self.next_episode_id,
            start_offset=0,
            original_length=count,
            transition_ids=torch.arange(self.next_transition_id, self.next_transition_id + count, dtype=torch.int64, device=device),
            collected_stage=stage,
        )
        retained = deque(self.episodes)
        retained.append(owned)
        total = self.num_transitions + count
        while total > self.capacity:
            first = retained[0]
            length = len(first["actions"])
            excess = total - self.capacity
            if policy.retention_mode == "whole_episode" or excess >= length:
                retained.popleft()
                total -= length
            else:
                tail = {}
                for key, value in first.items():
                    if isinstance(value, torch.Tensor):
                        tail[key] = value[excess:].detach().clone()
                    else:
                        tail[key] = value
                tail["start_offset"] = first["start_offset"] + excess
                retained[0] = tail
                total -= excess
        priority = self._priority
        if priority is not None:
            assert policy.type == "sequential_prioritized"
            priority = self._refresh_priority(priority, retained, (), policy)
        next_episode, next_transition = self.next_episode_id + 1, self.next_transition_id + count
        self.episodes, self.num_transitions = retained, total
        self.next_episode_id, self.next_transition_id = next_episode, next_transition
        self._priority = priority

    def _check_request(self, request: ReplayRequest) -> SequentialReplayRequest:
        policy, _ = self._configuration()
        if type(request) is not SequentialReplayRequest:
            raise ValueError("sequence replay requires SequentialReplayRequest")
        SequentialReplayRequest.__post_init__(request)
        if self._resolved_options(request.policy) != policy:
            raise ValueError("sequence request policy must match the persisted replay_options")
        return request

    @staticmethod
    def _sampleable(episodes: Sequence[Episode], request: SequentialReplayRequest) -> tuple[list[Episode], int]:
        valid = []
        count = 0
        for episode in episodes:
            length = len(episode["actions"])
            if request.policy.sequence_mode == "adaptive_prefix":
                valid.append(episode)
                count += length
            elif length >= request.sequence_length:
                valid.append(episode)
                count += length - request.sequence_length + 1
        return valid, count

    @replay_read
    def readiness(self, request: ReplayRequest) -> ReplayReadiness:
        return self._readiness(request)

    def _readiness(self, request: ReplayRequest) -> ReplayReadiness:
        request = self._check_request(request)
        episodes: Sequence[Episode] = self.episodes
        eligible = self.num_transitions
        if self._eligible_stages is not None:
            episodes = self._eligible_episodes()
            eligible = sum(len(episode["actions"]) for episode in episodes)
            if self.num_transitions and not eligible:
                return ReplayReadiness(False, self.num_transitions, 0, 0, "no_eligible_examples")
        valid, population = self._sampleable(episodes, request)
        if eligible < request.min_transitions:
            return ReplayReadiness(False, self.num_transitions, eligible, population, "warmup")
        if not population:
            return ReplayReadiness(False, self.num_transitions, eligible, 0, "window_unavailable")
        # Episodes too short to hold a window are retained but never sampled: they do not warm up.
        if sum(len(episode["actions"]) for episode in valid) < request.min_transitions:
            return ReplayReadiness(False, self.num_transitions, eligible, population, "warmup")
        if (
            request.policy.type == "sequential_prioritized"
            and request.policy.sampling_mode == per_sampling.SUCCESSIVE
            and request.batch_size > population
        ):
            return ReplayReadiness(False, self.num_transitions, eligible, population, "batch_unavailable")
        return ReplayReadiness(True, self.num_transitions, eligible, population, "ready")

    @replay_device_sample
    def sample_batch(self, request: ReplayRequest, *, lineage: RNGOperation | None) -> SequentialReplayBatch:
        ready = self._readiness(request)
        if not ready.ready:
            raise ValueError(
                f"sequence replay unavailable: {ready.reason}; retained={ready.retained_transitions}, sampleable={ready.sampleable_units}"
            )
        assert type(request) is SequentialReplayRequest
        if request.policy.type == "sequential_prioritized":
            return self._sample_prioritized(request)
        windows = self._windows(self._eligible_episodes(), request.sequence_length, request.policy.sequence_mode)
        selected = [random.choice(windows) for _ in range(request.batch_size)]
        population = len(windows)
        proposals = np.full(request.batch_size, 1.0 / population, dtype=np.float64)
        weights = np.ones(request.batch_size, dtype=np.float64)
        ids = np.asarray([int(episode["transition_ids"][end - 1]) for episode, _, end in selected], dtype=np.int64)
        objective = "anchor_transition" if request.policy.objective == "anchor_transition" else "window"
        receipt = SamplingReceipt(ids, weights, population, proposals, objective, "uniform")
        return self._pack_selected(request, selected, receipt, ids)

    def _sample_prioritized(self, request: SequentialReplayRequest) -> SequentialReplayBatch:
        state = self._priority
        assert state is not None
        policy = request.policy
        assert policy.type == "sequential_prioritized"
        staged = self._refresh_priority(state, self.episodes, (request.sequence_length,), policy)
        domain = next(item for item in staged.domains if item.sequence_length == request.sequence_length)
        rng = self._clone_rng(staged.rng)
        windows = self._windows(self.episodes, request.sequence_length, request.policy.sequence_mode)
        priorities, eligible = domain.priorities, self._eligible_stages
        if eligible is not None:
            positions = np.flatnonzero([eligible[episode["collected_stage"]] for episode, _, _ in windows])
            priorities = priorities[positions]
        receipt = per_sampling.sample_units(
            priorities,
            alpha=staged.config.alpha,
            beta=staged.beta,
            batch_size=request.batch_size,
            mode=policy.sampling_mode,
            rng=rng,
        )
        objective = "window"
        if request.policy.objective == "anchor_transition":
            objective = "anchor_transition"
        receipt = replace(receipt, objective_unit=objective)
        if eligible is not None:
            receipt = replace(receipt, indices=positions[receipt.indices])
        selected = [windows[int(index)] for index in receipt.indices]
        ids = np.asarray([domain.unit_ids[int(index)] for index in receipt.indices], dtype=np.int64)
        batch = self._pack_selected(request, selected, receipt, ids)
        committed = replace(staged, rng=rng)
        self._priority = committed
        return batch

    def _pack_selected(
        self, request: SequentialReplayRequest, selected: list[tuple[Episode, int, int]], receipt: SamplingReceipt, ids: np.ndarray
    ) -> SequentialReplayBatch:
        """Construct complete owned transport before a prioritized sample commits."""
        _, action_dim = self._configuration()
        device = self._effective_replay_device
        batch, length = request.batch_size, request.sequence_length
        width = selected[0][0]["observations"].shape[1]
        tensors: dict[str, Any] = {}
        for name in sorted(SEQUENTIAL_EPISODE_KEYS):
            shape: tuple[int, ...] = (batch, length)
            dtype = torch.float32
            if name in ("observations", "next_observations"):
                shape = (batch, length, width)
            elif name == "actions":
                dtype = torch.int64
            elif name == "dones":
                dtype = torch.bool
            tensors[name] = torch.zeros(shape, dtype=dtype, device=device)
        if self.reward_layout is not None:
            tensors["reward_evidence"] = torch.zeros((batch, length, self.reward_layout.width), dtype=torch.float32, device=device)
        tensors["next_action_masks"] = torch.zeros((batch, length, action_dim), dtype=torch.bool, device=device)
        tensors["legality_recorded"] = torch.zeros((batch, length), dtype=torch.bool, device=device)
        tensors["loss_mask"] = torch.zeros((batch, length), dtype=torch.bool, device=device)
        real_lengths = torch.empty(batch, dtype=torch.int64, device=device)
        for index, (episode, start, end) in enumerate(selected):
            size = end - start
            real_lengths[index] = size
            for name in (*self._captured_fields, "next_action_masks", "legality_recorded"):
                tensors[name][index, :size].copy_(episode[name][start:end])
            if request.policy.objective == "window_mean":
                tensors["loss_mask"][index, :size].fill_(True)
            else:
                tensors["loss_mask"][index, size - 1] = True
        return SequentialReplayBatch(
            reward_evidence=tensors.pop("reward_evidence") if self.reward_layout is not None else None,
            **tensors,
            reward_layout=self.reward_layout,
            lengths=real_lengths,
            unit_ids=torch.from_numpy(ids.copy()).to(device),
            weights=torch.from_numpy(receipt.weights.copy()).to(device),
            sampling=receipt,
        )

    def _priority_update_inputs(
        self, unit_ids: object, td_errors: object, *, loss_mask: object
    ) -> tuple[SequentialPrioritizedReplayPolicy, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        for value in (unit_ids, td_errors, loss_mask):
            if type(value) is not torch.Tensor or object.__getattribute__(value, "__dict__"):
                raise ValueError("priority updates require plain tensors without instance overrides")
            if value.layout != torch.strided or value.is_nested or value.device.type == "meta":
                raise ValueError("priority updates require dense tensors with concrete storage")
        if not isinstance(unit_ids, torch.Tensor) or unit_ids.dtype != torch.int64 or unit_ids.ndim != 1 or not unit_ids.numel():
            raise ValueError("priority unit_ids must be nonempty int64[B]")
        if (
            not isinstance(td_errors, torch.Tensor)
            or not td_errors.dtype.is_floating_point
            or td_errors.ndim != 2
            or td_errors.shape[0] != unit_ids.numel()
            or td_errors.shape[1] < 1
        ):
            raise ValueError("priority td_errors must be real floating[B,W] with W>0")
        if (
            not isinstance(loss_mask, torch.Tensor)
            or loss_mask.dtype != torch.bool
            or loss_mask.shape != td_errors.shape
            or loss_mask.device != td_errors.device
        ):
            raise ValueError("priority loss_mask must be bool[B,W] on the TD error device")
        # Window construction reads action lengths, never action values. Validate
        # their concrete owners before __len__ can dispatch to caller code.
        if type(self.episodes) is not deque:
            raise ValueError("priority updates require concrete retained action storage")
        lengths = []
        for episode in self.episodes:
            if type(episode) is not dict or any(type(key) is not str for key in episode) or "actions" not in episode:
                raise ValueError("priority updates require concrete retained action rows")
            actions = episode["actions"]
            if type(actions) is not torch.Tensor or object.__getattribute__(actions, "__dict__") or actions.is_nested or actions.ndim != 1:
                raise ValueError("priority updates require a plain retained action vector")
            lengths.append(actions.shape[0])
        state = self._priority
        assert state is not None
        _require_priority_material(state)
        stored_policy, _ = self._configuration()
        policy = self._resolved_options(stored_policy)
        if policy.type != "sequential_prioritized":
            raise ValueError("priority updates require a prioritized replay policy")
        for domain in state.domains:
            window_count = sum(lengths)
            if policy.sequence_mode == "fixed_full":
                window_count = sum(max(0, length - domain.sequence_length + 1) for length in lengths)
            if len(domain.unit_ids) != window_count:
                raise ValueError("priority unit population differs from retained action geometry")
        return policy, (unit_ids, td_errors, loss_mask)

    @replay_local(mutation=True, ordinary_serialization=False)
    def update_priorities(self, unit_ids: torch.Tensor, td_errors: torch.Tensor, *, loss_mask: torch.Tensor) -> None:
        """Reduce selected real context errors and atomically replace affected domains."""
        state = self._priority
        if state is None:
            raise ValueError("update_priorities requires explicitly prioritized sequence replay")
        policy, _ = self._priority_update_inputs(unit_ids, td_errors, loss_mask=loss_mask)
        lookup: dict[int, tuple[int, int]] = {}
        for domain in state.domains:
            windows = self._windows(self.episodes, domain.sequence_length, policy.sequence_mode)
            for handle, window in zip(domain.unit_ids, windows, strict=True):
                lookup[handle] = (domain.sequence_length, window[2] - window[1])
        handles = unit_ids.detach().cpu().tolist()
        errors = td_errors.detach().to(device="cpu", dtype=torch.float64).numpy()
        masks = loss_mask.detach().cpu().numpy()
        reduced: dict[int, float] = {}
        for row, handle in enumerate(handles):
            if handle not in lookup:
                raise ValueError(f"priority unit ID {handle} is unknown or retired")
            _, size = lookup[handle]
            if size > errors.shape[1]:
                raise ValueError(f"priority TD width does not cover real context for unit {handle}")
            expected = np.zeros(errors.shape[1], dtype=np.bool_)
            if policy.objective == "anchor_transition":
                expected[size - 1] = True
            else:
                expected[:size] = True
            if not np.array_equal(masks[row], expected):
                raise ValueError(f"priority loss_mask differs from the canonical real objective for unit {handle}")
            values = np.abs(errors[row, expected])
            if not np.isfinite(values).all():
                raise ValueError(f"priority selected TD errors must be finite for unit {handle}")
            magnitude = float(values.max())
            objective = policy.sequence_objective
            if objective.type == "window_mean" and objective.priority_reduction == "mean_abs" and magnitude > 0:
                magnitude *= float((values / magnitude).mean(dtype=np.float64))
            priority = magnitude + _PRIORITY_EPSILON
            if not math.isfinite(priority) or priority < _PRIORITY_EPSILON:
                raise ValueError(f"priority reduction is not finite representable for unit {handle}")
            if handle in reduced:
                reduced[handle] = max(reduced[handle], priority)
            else:
                reduced[handle] = priority
        domains = []
        for domain in state.domains:
            if any(handle in reduced for handle in domain.unit_ids):
                priorities = domain.priorities.copy()
                for index, handle in enumerate(domain.unit_ids):
                    if handle in reduced:
                        priorities[index] = reduced[handle]
                domain = self._owned_domain(domain.sequence_length, domain.window_keys, domain.unit_ids, priorities)
                self._support(state, domain.priorities, policy)
            domains.append(domain)
        maximum = max(state.max_priority, max(reduced.values()))
        committed = replace(state, domains=tuple(domains), max_priority=maximum)
        self._priority = committed

    @replay_mutation
    def remap_priorities(self, rule: PriorityRule, *, active_stage: int) -> None:
        """Apply a stage change's rule to every retained window, eligible or not, drawn or not, and to the running maximum."""
        state = self._priority
        if state is None:
            raise ValueError("remap_priorities requires explicitly prioritized sequence replay")
        policy, _ = self._configuration()
        assert policy.type == "sequential_prioritized"
        stages: list[int] = []
        for domain in state.domains:
            stages.extend(
                episode["collected_stage"] for episode, _, _ in self._windows(self.episodes, domain.sequence_length, policy.sequence_mode)
            )
        drawn = len(stages)
        stages.extend(episode["collected_stage"] for episode in self.episodes)
        starts = np.asarray([state.starts[episode["episode_id"]] for episode in self.episodes], dtype=np.float64)
        priorities = np.concatenate([*(domain.priorities for domain in state.domains), starts])
        mapped, maximum = mapped_priorities(
            rule, priorities, np.asarray(stages, dtype=np.int64), maximum=state.max_priority, active_stage=active_stage
        )
        domains, start = [], 0
        for domain in state.domains:
            end = start + len(domain.unit_ids)
            domains.append(self._owned_domain(domain.sequence_length, domain.window_keys, domain.unit_ids, mapped[start:end]))
            start = end
        kept = maximum == state.max_priority and np.array_equal(mapped, priorities)
        held = mapped
        if state.domains:
            held = mapped[:drawn]  # A start counts towards the maximum only while undrawn windows hold it.
        maximum = max(maximum, float(held.max(initial=0.0)))
        self._support(state, np.append(mapped, maximum), policy)
        lowered = any((state.floor_lowered, maximum < _INITIAL_PRIORITY, bool((mapped < _PRIORITY_EPSILON).any())))
        self._priority = replace(
            state,
            domains=tuple(domains),
            max_priority=maximum,
            floor_lowered=lowered,
            remapped=any((state.remapped, not kept)),
            starts=dict(zip(state.starts, mapped[drawn:].tolist(), strict=True)),
        )

    def _priority_payload(self, state: _PriorityState, policy: SequentialPrioritizedReplayPolicy) -> dict[str, Any]:
        config = state.config
        return {
            "priority_state_version": 1,
            "alpha": config.alpha,
            "beta_initial": config.beta_initial,
            "beta": state.beta,
            "beta_annealing": config.beta_annealing,
            "beta_episode_horizon": config.beta_episode_horizon,
            "completed_episodes": state.completed_episodes,
            "origin": config.origin,
            "sampling_mode": policy.sampling_mode,
            "objective_unit": "anchor_transition" if policy.objective == "anchor_transition" else "window",
            "weight_rule": per_sampling.WEIGHT_RULES[policy.sampling_mode],
            "weight_normalization": "none",
            "unit_identity_rule": "context_endpoints_per_length_v1",
            "new_unit_priority_rule": "running_max_or_mapped_episode_start_v2",
            "initial_priority": _INITIAL_PRIORITY,
            "priority_epsilon": _PRIORITY_EPSILON,
            "max_priority": state.max_priority,
            "floor_lowered": state.floor_lowered,
            "remapped": state.remapped,
            "start_priorities": torch.tensor(list(state.starts.values()), dtype=torch.float64, device="cpu"),
            "next_unit_id": state.next_unit_id,
            "initialization": dict(state.initialization),
            "rng": self._encode_rng(state.rng),
            "domains": [
                {
                    "sequence_length": item.sequence_length,
                    "window_keys": torch.tensor(item.window_keys, dtype=torch.int64, device="cpu").reshape(-1, 3),
                    "unit_ids": torch.tensor(item.unit_ids, dtype=torch.int64, device="cpu"),
                    "priorities": torch.tensor(item.priorities.copy(), dtype=torch.float64, device="cpu"),
                }
                for item in state.domains
            ],
        }

    @staticmethod
    def _priority_float(value: object, field: str, *, minimum: float, maximum: float) -> float:
        if type(value) is not float or not math.isfinite(value) or not minimum <= value <= maximum:
            raise ValueError(f"priority {field} requires a finite Python float in [{minimum},{maximum}]")
        return value

    def _validate_priority(
        self, payload: object, episodes: tuple[Episode, ...], policy: SequentialPrioritizedReplayPolicy, *, prefix: ReplayPrefix
    ) -> _PriorityState:
        if not isinstance(payload, Mapping) or set(payload) != _PRIORITY_KEYS:
            raise ValueError("Sequential priority_state key set mismatch")
        if type(payload["priority_state_version"]) is not int or payload["priority_state_version"] != 1:
            raise ValueError("priority_state_version must be exact integer1")
        floats = {name: self._priority_float(payload[name], name, minimum=0.0, maximum=1.0) for name in ("alpha", "beta_initial", "beta")}
        flag, origin = payload["beta_annealing"], payload["origin"]
        if type(flag) is not bool or type(origin) is not str or not origin.strip():
            raise ValueError("priority beta_annealing/origin require exact bool and nonempty string")
        horizon = self._priority_int(payload["beta_episode_horizon"], "beta_episode_horizon", minimum=1)
        tick = self._priority_int(payload["completed_episodes"], "completed_episodes", minimum=0)
        config = _PriorityConfig(floats["alpha"], floats["beta_initial"], flag, horizon, origin)
        if floats["beta"] != self._effective_beta(config, tick):
            raise ValueError("priority beta disagrees with the recorded episode-based schedule")
        declarations = {
            "sampling_mode": policy.sampling_mode,
            "objective_unit": "anchor_transition" if policy.objective == "anchor_transition" else "window",
            "weight_rule": per_sampling.WEIGHT_RULES[policy.sampling_mode],
            "weight_normalization": "none",
            "unit_identity_rule": "context_endpoints_per_length_v1",
            "new_unit_priority_rule": "running_max_or_mapped_episode_start_v2",
            "initial_priority": _INITIAL_PRIORITY,
            "priority_epsilon": _PRIORITY_EPSILON,
        }
        if any(type(payload[name]) is not type(value) or payload[name] != value for name, value in declarations.items()):
            raise ValueError("priority receipt/algorithm declarations contradict resolved replay options or version1")
        lowered, remapped = payload["floor_lowered"], payload["remapped"]
        if type(lowered) is not bool or type(remapped) is not bool or (lowered and not remapped):
            raise ValueError("priority floor_lowered and remapped must be exact bools, and only a remapping lowers the floor")
        floor, lowest_maximum = _PRIORITY_EPSILON, _INITIAL_PRIORITY
        if lowered:
            floor = lowest_maximum = math.ulp(0.0)  # A stage-change rule may give any positive priority.
        maximum = self._priority_float(payload["max_priority"], "max_priority", minimum=lowest_maximum, maximum=float("inf"))
        starts = self._require_tensor(payload, "start_priorities", dtype=torch.float64, shape=(len(episodes),), prefix=prefix)
        if starts.device != torch.device("cpu"):
            raise ValueError("priority start_priorities must be owned CPU transport")
        highest_start = maximum
        if remapped:
            highest_start = float("inf")  # A drawn window may already have replaced a higher start.
        if not bool((torch.isfinite(starts) & (starts >= floor) & (starts <= highest_start)).all()):
            raise ValueError("priority start_priorities must be finite and respect epsilon and recorded running maximum")
        next_id = self._priority_int(payload["next_unit_id"], "next_unit_id", minimum=0)
        initialization = payload["initialization"]
        if not isinstance(initialization, Mapping):
            raise ValueError("priority initialization must be an exact provenance mapping")
        if any(type(key) is not str for key in initialization) or type(initialization.get("kind")) is not str:
            raise ValueError("priority initialization requires exact string keys/kind")
        if set(initialization) != {"kind"} or initialization["kind"] not in ("explicit_factory", "current_uniform_owner"):
            raise ValueError("priority initialization provenance is unsupported")
        rng = self._decode_rng(payload["rng"])
        records = payload["domains"]
        if not isinstance(records, list):
            raise ValueError("priority domains must be a list sorted by sequence_length")
        domains = []
        known: set[int] = set()
        last_length = 0
        for record in records:
            if not isinstance(record, Mapping) or set(record) != {"sequence_length", "window_keys", "unit_ids", "priorities"}:
                raise ValueError("priority domain key set mismatch")
            length = record["sequence_length"]
            if type(length) is not int or length <= last_length:
                raise ValueError("priority sequence lengths must be positive unique ordered exact integers")
            windows = self._windows(episodes, length, policy.sequence_mode)
            prefix.values.extend(episode["transition_ids"] for episode, _, _ in windows)
            keys: tuple[tuple[int, int, int], ...] = ()
            keys_known = True
            if prefix.planning:
                keys_known = all(episode["transition_ids"].device.type == "cpu" for episode, _, _ in windows)
            if keys_known:
                keys = tuple(self._window_key(window) for window in windows)
            size = len(windows)
            key_tensor = self._require_tensor(record, "window_keys", dtype=torch.int64, shape=(size, 3), prefix=prefix)
            ids = self._require_tensor(record, "unit_ids", dtype=torch.int64, shape=(size,), prefix=prefix)
            priorities = self._require_tensor(record, "priorities", dtype=torch.float64, shape=(size,), prefix=prefix)
            if any(item.device != torch.device("cpu") for item in (key_tensor, ids, priorities)):
                raise ValueError("priority domain tensors must be owned CPU transport")
            actual_keys = tuple(tuple(row) for row in key_tensor.tolist())
            if keys_known and actual_keys != keys:
                raise ValueError("priority domain window_keys do not equal the complete canonical context population")
            handles = tuple(ids.tolist())
            if any(handle < 0 or handle >= next_id or handle in known for handle in handles) or len(set(handles)) != size:
                raise ValueError("priority domain unit_ids must be globally unique active handles below next_unit_id")
            if bool(((priorities < floor) | (priorities > maximum)).any()):
                raise ValueError("priority domain priorities must respect epsilon and recorded running maximum")
            known.update(handles)
            if not prefix.planning:
                domains.append(self._owned_domain(length, keys, handles, priorities.detach().numpy()))
            last_length = length
        return _PriorityState(
            config,
            floats["beta"],
            tick,
            rng,
            maximum,
            lowered,
            remapped,
            dict(zip((episode["episode_id"] for episode in episodes), starts.tolist(), strict=True)),
            next_id,
            tuple(domains),
            dict(initialization),
        )

    def _serialize_current(self) -> dict[str, Any]:
        policy, action_dim = self._configuration()
        result = {
            "replay_kind": SEQUENTIAL_REPLAY_BUFFER_KIND,
            "format_version": SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION,
            "reward_layout": layout_record(self.reward_layout),
            "capacity": self.capacity,
            "num_transitions": self.num_transitions,
            "action_dim": action_dim,
            "legality_mode": self.legality_mode,
            "replay_options": policy.model_dump(),
            "next_episode_id": self.next_episode_id,
            "next_transition_id": self.next_transition_id,
            "episodes": [self._own_fragment(episode, device=torch.device("cpu")) for episode in self.episodes],
        }
        if self._priority is not None:
            assert policy.type == "sequential_prioritized"
            result["format_version"] = SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION
            result["priority_state"] = self._priority_payload(self._priority, policy)
        return result

    def _wire_version(self, state: Mapping[str, Any]) -> int:
        _require_plain_payload(state)
        if not isinstance(state, Mapping):
            raise ValueError("Sequential replay checkpoint payload must be a mapping")
        version = state.get("format_version")
        if type(version) is not int or version not in (
            SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION,
            SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION,
        ):
            expected = f"{SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION} or {SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION}"
            if type(version) is int:
                raise ValueError(f"Sequential checkpoint requires current format_version {expected}; got {version}")
            raise ValueError(f"Sequential checkpoint requires current format_version {expected} as an exact integer")
        return version

    def _validate_serialized(
        self, state: Mapping[str, Any], *, expected_obs_dim: int | None, prefix: ReplayPrefix
    ) -> _ValidatedSequentialState:
        if expected_obs_dim is not None:
            self._require_int(expected_obs_dim, "expected_obs_dim", minimum=1, maximum=_MAX_ID)
        version = self._wire_version(state)
        if type(state.get("replay_kind")) is not str or state.get("replay_kind") != SEQUENTIAL_REPLAY_BUFFER_KIND:
            raise ValueError("Sequential checkpoint replay_kind must be sequential")
        expected_keys = SEQUENTIAL_REPLAY_BUFFER_STATE_KEYS
        if version == SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION:
            expected_keys = expected_keys | {"priority_state"}
        if set(state) != expected_keys:
            raise ValueError(f"Sequential checkpoint key set mismatch for captured format{version}")
        require_layout(self.reward_layout, state["reward_layout"], prefix)
        integer_fields = ("capacity", "num_transitions", "action_dim", "next_episode_id", "next_transition_id")
        if any(type(state[name]) is not int for name in integer_fields):
            raise ValueError("Sequential captured counts, geometry and identity counters require exact integers")
        capacity = self._require_int(state["capacity"], "capacity", minimum=1, maximum=_MAX_ID)
        if capacity != self.capacity:
            raise ValueError("Sequential checkpoint capacity differs from current capacity")
        count = self._require_int(state["num_transitions"], "num_transitions", minimum=0, maximum=capacity)
        action_dim = self._require_int(state["action_dim"], "action_dim", minimum=1, maximum=_MAX_ID)
        mode = state["legality_mode"]
        if type(mode) is not str or mode not in ("captured", "unconstrained"):
            raise ValueError("Sequential checkpoint legality_mode is unsupported")
        policy = decode_sequential_replay_policy(state["replay_options"], format_version=version)
        if self._configured and (action_dim != self.action_dim or mode != self.legality_mode or policy != self.replay_options):
            raise ValueError("Sequential checkpoint action/legality/replay_options differ from configured storage")
        next_episode = self._require_int(state["next_episode_id"], "next_episode_id", minimum=0, maximum=_MAX_ID)
        next_transition = self._require_int(state["next_transition_id"], "next_transition_id", minimum=0, maximum=_MAX_ID)
        if not isinstance(state["episodes"], list):
            raise ValueError("Sequential checkpoint episodes must be a list")
        width = expected_obs_dim
        if self.episodes:
            current = self.episodes[0]["observations"].shape[1]
            if width is not None and width != current:
                raise ValueError("Sequential checkpoint expected observation width differs from current storage")
            width = current
        episodes = []
        total, last_episode, last_transition = 0, -1, -1
        expected_episode = _CURRENT_EPISODE_KEYS | self._captured_fields
        for record in state["episodes"]:
            if not isinstance(record, Mapping) or set(record) != expected_episode:
                raise ValueError("Sequential captured fragment key set mismatch")
            if any(type(record[name]) is not int for name in ("episode_id", "original_length", "start_offset", "collected_stage")):
                raise ValueError("Sequential captured fragment metadata requires exact integers")
            rows = self._captured_rows(
                {name: record[name] for name in self._captured_fields},
                record["next_action_masks"],
                record["legality_recorded"],
                action_dim=action_dim,
                legality_mode=mode,
                expected_obs_dim=width,
                prefix=prefix,
                adapter=False,
                restoring=True,
            )
            length = len(rows["actions"])
            width = rows["observations"].shape[1]
            episode_id = self._require_int(record["episode_id"], "episode_id", minimum=0, maximum=_MAX_ID)
            original_length = self._require_int(record["original_length"], "original_length", minimum=1, maximum=_MAX_ID)
            offset = self._require_int(record["start_offset"], "start_offset", minimum=0, maximum=_MAX_ID)
            stage = check_stage(record["collected_stage"], "Sequential checkpoint collected_stage")
            if offset + length > original_length or episode_id <= last_episode or episode_id >= next_episode:
                raise ValueError("Sequential fragment bounds or episode identity ordering are inconsistent")
            if policy.retention_mode == "whole_episode" and (offset != 0 or length != original_length):
                raise ValueError("whole_episode retention cannot claim partial fragments")
            ids = self._require_tensor(record, "transition_ids", dtype=torch.int64, shape=(length,), prefix=prefix)
            if ids.device != rows["observations"].device:
                raise ValueError("Sequential transition_ids must be ordered nonnegative int64 real-row IDs")
            prefix.require(
                lambda: not bool((ids < 0).any()) and not bool((ids[1:] <= ids[:-1]).any()),
                "Sequential transition_ids must be ordered nonnegative int64 real-row IDs",
                (ids,),
            )
            last = last_transition
            if not prefix.planning or ids.device.type == "cpu":
                first, last = int(ids[0]), int(ids[-1])
                if first <= last_transition or last >= next_transition:
                    raise ValueError("Sequential transition IDs overlap or exceed their persisted next-ID counter")
            rows.update(
                episode_id=episode_id, start_offset=offset, original_length=original_length, transition_ids=ids, collected_stage=stage
            )
            prefix.values.append(rows)
            episodes.append(rows if prefix.planning else self._own_fragment(rows, device=rows["observations"].device))
            total += length
            last_episode, last_transition = episode_id, last
        if total != count:
            raise ValueError("Sequential checkpoint num_transitions differs from real fragment row total")
        priority = None
        if policy.type == "sequential_prioritized":
            priority = self._validate_priority(state["priority_state"], tuple(episodes), policy, prefix=prefix)
        self._check_captured_compatibility(action_dim, mode, policy, priority)
        return _ValidatedCapturedState(
            count, tuple(episodes), capacity, self.reward_layout, action_dim, mode, policy, next_episode, next_transition, priority
        )
