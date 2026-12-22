"""
Vectorized population manager.

Coordinates multiple agents with shared curriculum and exploration strategies.
Manages Q-networks, replay buffers, and training loops.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import math
import os
import threading
import weakref
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from numbers import Real
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast, get_args

import numpy as np
import torch
import torch.nn as nn

from townlet.agent.network_factory import NetworkFactory
from townlet.agent.networks import QNetwork
from townlet.agent.optimizer_factory import OptimizerFactory
from townlet.config.brain_config import BrainConfig
from townlet.config.exploration_policy import ExplorationRuntime, IntrinsicStepHandoff
from townlet.config.learner_config import LearnerConfig, ReplayBufferConfig
from townlet.config.run_config import RunConfig
from townlet.curriculum.base import CurriculumManager
from townlet.environment.action_mask_builder import exhausted_mask
from townlet.environment.reward_ledger import RewardRow, accumulate_rows, derive_composition
from townlet.exploration.action_selection import epsilon_greedy_action_selection_eligible, world_selection_draws
from townlet.exploration.rng_custody import process_rng_domain
from townlet.measures import WorldEnding, lane_progress
from townlet.population.base import PopulationManager
from townlet.population.runtime_registry import AgentRuntimeRegistry
from townlet.training.checkpoint_utils import TokenRosterReport, load_token_network_state_by_type
from townlet.training.clock_ledger import ClockLedger, PreparedVectorStep
from townlet.training.dqn_learner import DQNLearner
from townlet.training.episode import CompletionReason, EpisodeCompletion, LaneOutcome, RunnerCompletionReason, freeze_lane_outcome
from townlet.training.prioritized_replay_buffer import (
    PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION,
    PRIORITIZED_REPLAY_BUFFER_KIND,
    PrioritizedReplayBuffer,
)
from townlet.training.q_targets import RewardScale
from townlet.training.replay_buffer import REPLAY_BUFFER_FORMAT_VERSION, REPLAY_BUFFER_KIND, CapturedRows, ReplayBuffer
from townlet.training.replay_contract import (
    AnchorTransitionPriority,
    FlatReplayRequest,
    HistoricalLegalityUnavailable,
    PrioritizedReplayPolicy,
    ReplayBatch,
    ReplayPolicy,
    ReplayReadiness,
    ReplayRequest,
    SequentialPrioritizedReplayPolicy,
    SequentialReplayRequest,
    SequentialUniformReplayPolicy,
    UniformReplayPolicy,
    WindowMeanPriority,
)
from townlet.training.replay_stages import PriorityRule, check_eligible_stages, check_stage
from townlet.training.reward_evidence import RewardLayout
from townlet.training.sequential_replay_buffer import (
    SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION,
    SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION,
    SEQUENTIAL_REPLAY_BUFFER_KIND,
    SequentialReplayBuffer,
)
from townlet.training.state import BatchedAgentState
from townlet.training.telemetry import (
    EMPTY_EPISODE_TELEMETRY,
    CuriosityTelemetry,
    EpisodeTelemetry,
    HiddenResetTelemetry,
    ReplayTelemetry,
)
from townlet.training.transfer import (
    ParameterPolicy,
    StateDisposition,
    StatePolicy,
    TransferArtifact,
    TransferReport,
    describe_changes,
    prepare_transfer,
)

if TYPE_CHECKING:
    from townlet.environment.vectorized_env import TokenTransferBoundary, VectorizedHamletEnv

_logger = logging.getLogger(__name__)

POPULATION_CHECKPOINT_FORMAT_VERSION = 23  # Replay records collection stages and a running reward scale records its origin.
# 1.1.0: reward telemetry carries the composition component.
TELEMETRY_SCHEMA_VERSION = "2.0.0"
POPULATION_CHECKPOINT_KEYS = frozenset(
    {
        "version",
        "q_network",
        "optimizer",
        "optimizer_parameter_updates",
        "optimizer_update_origin",
        "reward_transform",
        "scheduler",
        "total_steps",
        "exploration_state",
        "universe_metadata",
        "target_network",
        "training_step_counter",
        "replay_buffer",
        "clock_ledger",
        "vector_step_progress",
    }
)
POPULATION_UNIVERSE_METADATA_KEYS = frozenset(
    {
        "agent_state_names",
        "obs_dim",
        "observation_schema_hash",
        "action_dim",
    }
)

EpisodeContainer = dict[str, list[torch.Tensor]]
ReplayStorage = ReplayBuffer | SequentialReplayBuffer | PrioritizedReplayBuffer


_CURRENT_REPLAY_FORMATS = {
    "uniform": (REPLAY_BUFFER_KIND, REPLAY_BUFFER_FORMAT_VERSION),
    "prioritized": (PRIORITIZED_REPLAY_BUFFER_KIND, PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION),
    "sequential_uniform": (SEQUENTIAL_REPLAY_BUFFER_KIND, SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION),
    "sequential_prioritized": (SEQUENTIAL_REPLAY_BUFFER_KIND, SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION),
}


class NativePopulationData:
    """Opaque owned data preparation; never a boundary/install permission."""

    __slots__ = ("__weakref__",)

    def __reduce__(self) -> Any:
        raise TypeError("Native population data cannot be serialized or copied")


_NATIVE_DATA_ISSUERS: weakref.WeakKeyDictionary[NativePopulationData, weakref.ReferenceType[Any]] = weakref.WeakKeyDictionary()


def validate_native_population_data(*, plan: object, owner: object) -> None:
    """Authenticate a staged child's genuine POP plan, without granting install authority."""
    if type(plan) is not NativePopulationData:
        raise ValueError("Foreign native population data")
    issuer_ref = _NATIVE_DATA_ISSUERS.get(plan)
    if issuer_ref is None:
        raise ValueError("Foreign or expired native population data")
    issuer = issuer_ref()
    if not isinstance(issuer, VectorizedPopulation):
        raise ValueError("Foreign or expired native population data")
    VectorizedPopulation.validate_native_restore_plan(issuer, plan=plan, owner=owner)


@dataclass(frozen=True)
class _VectorStep:
    vector_tick: int
    accepted: Any
    world_ids: tuple[str, ...]
    predecessor: torch.Tensor
    actions: torch.Tensor
    active_on_entry: torch.Tensor


@dataclass(frozen=True, slots=True)
class _PopulationReading:
    accepted: Any
    vector_tick: int
    observation: torch.Tensor
    env_dones: torch.Tensor
    env_counts: torch.Tensor
    completed: torch.Tensor
    counts: torch.Tensor
    action_masks: torch.Tensor | None


@dataclass(slots=True)
class _InitialDecision:
    accepted: Any
    reset: Any
    retired_world_ids: tuple[str, ...]
    retired: torch.Tensor
    participation: Any


@dataclass(slots=True)
class _InitialReset:
    record: Any
    retired_world_ids: tuple[str, ...]
    revision: int
    before: _PopulationReading
    intent: Any
    prepared: Any
    ready: Any
    decision: _InitialDecision | None
    candidate: _PopulationReading | None
    observation: torch.Tensor
    completed: torch.Tensor
    next_revision: int


@dataclass(frozen=True, slots=True)
class _SelectionFrame:
    accepted: Any
    reset: Any
    decision: _InitialDecision | None
    prior: _PopulationReading | None
    revision: int
    observation: torch.Tensor
    completed: torch.Tensor
    counts: torch.Tensor
    env_phase: str


@dataclass(frozen=True)
class _ReplaySetup:
    policy: ReplayPolicy
    rng: np.random.Generator
    horizon: int
    tick: int

    @classmethod
    def create(cls, replay: ReplayBufferConfig, run: RunConfig, tick: int) -> _ReplaySetup:
        if type(tick) is not int or tick < 0:
            raise ValueError("current_vector_tick must be an exact integer >= 0")
        policy: ReplayPolicy
        if replay.type == "sequential_prioritized":
            objective = replay.sequence_objective
            policy = SequentialPrioritizedReplayPolicy(
                type=replay.type,
                sampling_mode=replay.sampling_mode,
                sequence_mode=replay.sequence_mode,
                retention_mode=replay.retention_mode,
                sequence_objective=(
                    WindowMeanPriority(type=objective.type, priority_reduction=objective.priority_reduction)
                    if objective.type == "window_mean"
                    else AnchorTransitionPriority(type=objective.type)
                ),
            )
        elif replay.type == "sequential_uniform":
            policy = SequentialUniformReplayPolicy(
                type=replay.type,
                sequence_mode=replay.sequence_mode,
                retention_mode=replay.retention_mode,
                sequence_objective=replay.sequence_objective,
            )
        elif replay.type == "prioritized":
            policy = PrioritizedReplayPolicy(type=replay.type, sampling_mode=replay.sampling_mode)
        else:
            policy = UniformReplayPolicy(type=replay.type)
        return cls(policy, np.random.Generator(np.random.PCG64(run.identity.seed)), run.identity.episodes, tick)


class VectorizedPopulation(PopulationManager):
    """
    Vectorized population manager.

    Coordinates training for num_agents parallel agents with shared
    curriculum and exploration strategies.
    """

    def __init__(
        self,
        env: VectorizedHamletEnv,
        curriculum: CurriculumManager,
        exploration: ExplorationRuntime,
        agent_ids: list[str],
        device: torch.device,
        brain_config: BrainConfig,
        learner_config: LearnerConfig,
        run_config: RunConfig,
        obs_dim: int,
        action_dim: int,
    ):
        self._initialize(
            env,
            curriculum,
            exploration,
            agent_ids,
            device,
            brain_config,
            learner_config,
            run_config,
            obs_dim,
            action_dim,
            None,
        )

    @classmethod
    def for_training(
        cls,
        *,
        env: VectorizedHamletEnv,
        curriculum: CurriculumManager,
        exploration: ExplorationRuntime,
        agent_ids: list[str],
        device: torch.device,
        brain_config: BrainConfig,
        learner_config: LearnerConfig,
        run_config: RunConfig,
        obs_dim: int,
        action_dim: int,
        current_vector_tick: int,
    ) -> VectorizedPopulation:
        """Construct the selected learner with explicit owned replay policy and clock."""
        setup = _ReplaySetup.create(learner_config.replay, run_config, current_vector_tick)
        population = cls.__new__(cls)
        population._initialize(
            env,
            curriculum,
            exploration,
            agent_ids,
            device,
            brain_config,
            learner_config,
            run_config,
            obs_dim,
            action_dim,
            setup,
        )
        return population

    def _initialize(
        self,
        env: VectorizedHamletEnv,
        curriculum: CurriculumManager,
        exploration: ExplorationRuntime,
        agent_ids: list[str],
        device: torch.device,
        brain_config: BrainConfig,
        learner_config: LearnerConfig,
        run_config: RunConfig,
        obs_dim: int,
        action_dim: int,
        replay_setup: _ReplaySetup | None,
    ) -> None:
        """
        Initialize vectorized population.

        Args:
            env: Vectorized environment (must have a compiled `token_spec`)
            curriculum: Curriculum manager
            exploration: Exploration strategy
            agent_ids: List of agent identifiers
            device: PyTorch device
            obs_dim: Observation dimension
            action_dim: Action dimension from the compiled action space
            brain_config: Network slots
            learner_config: Learner declarations including replay and update policy
            run_config: Run declarations including replay seed and annealing horizon
        """
        # The compiled brain configuration is mandatory runtime input.
        if brain_config is None:
            raise ValueError(
                "brain_config is required. Provide brain.yaml configuration for all training runs. "
                "See docs/config-schemas/brain.md for examples."
            )
        if not isinstance(exploration, ExplorationRuntime):
            raise TypeError("Population requires the selected current ExplorationRuntime")

        # The compiled token artifact is the observation ABI (unit-3 cut). It is required
        # and set by VectorizedHamletEnv from the compiled universe; no alternate source exists.
        if getattr(env, "token_spec", None) is None:
            raise ValueError(
                "env.token_spec is required. The environment must carry the compiled TokenSpec "
                "from the compiled universe. This is set automatically by VectorizedHamletEnv."
            )
        self.token_spec = env.token_spec

        self.env = env
        self.curriculum = curriculum
        self.exploration = exploration
        self.agent_ids = agent_ids
        self.num_agents = len(agent_ids)
        self.device = device
        self.brain_config = brain_config

        # Component callers can supply their own replay geometry. The reward units
        # of a trained head always come from its selected compiled level.
        expected_transform = env.universe.get_level(env.level_name).learner.reward_transform
        if learner_config.reward_transform != expected_transform or env.level.learner.reward_transform != expected_transform:
            raise ValueError("Population reward_transform differs from the selected compiled learner")
        self._compiled_reward_transform = expected_transform
        self._reward_layout = RewardLayout.compile(env.universe.get_level(env.level_name).reward_program)
        self.learner_config = learner_config
        self.run_config = run_config
        replay = learner_config.replay

        self.action_dim = action_dim

        # Agent runtime metrics (telemetry + reward baseline source of truth)
        self.runtime_registry = AgentRuntimeRegistry(agent_ids=agent_ids, device=device)
        self.env.attach_runtime_registry(self.runtime_registry)

        # Wire exploration module to environment for intrinsic reward computation
        self.env.set_exploration_runtime(exploration=exploration, claim_vector_step=self.claim_vector_step)

        # The owned receipt's last-update TD reading, and this batch episode's telemetry.
        self.last_td_error = 0.0
        self.last_training_step = 0
        self._episode_telemetry: EpisodeTelemetry = EMPTY_EPISODE_TELEMETRY
        self._last_learner_batch: ReplayBatch | None = None

        # Q-network (shared across all agents for now)
        # Store params needed for network building helper
        self._obs_dim = obs_dim

        # Build network using DRY helper (POP-001)
        self.q_network: nn.Module = self._build_network(brain_config, obs_dim, action_dim, env).to(device)

        # Set is_recurrent flag from brain_config
        self.is_recurrent = brain_config.memory.type == "lstm"

        self.is_token_native = brain_config.encoder.type == "token_set"

        # Target network (stabilises training for both feed-forward and recurrent agents)
        # Build using DRY helper (POP-001)
        self.target_network: nn.Module = self._build_network(brain_config, obs_dim, action_dim, env).to(device)

        # Initialize common target network state
        self.target_network.load_state_dict(self.q_network.state_dict())
        # Dropout belongs to the learning update only: rollout and action selection read the
        # online network in eval mode, and the target network never leaves it.
        self.q_network.eval()
        self.target_network.eval()
        self.training_step_counter = 0
        self._optimizer_update_origin: dict[str, int] | None = None

        # Optimizer and scheduler from the learner declaration
        self.optimizer, self.scheduler = OptimizerFactory.build(
            config=learner_config.optimizer,
            parameters=self.q_network.parameters(),
        )
        self._optimizer_parameter_updates = tuple(0 for group in self.optimizer.param_groups for _ in group["params"])
        self._scheduler_initial_epoch: int | None = None
        if self.scheduler is not None:
            self._scheduler_initial_epoch = self.scheduler.last_epoch

        self._learner = DQNLearner(
            algorithm=learner_config.algorithm,
            reward_transform=self._compiled_reward_transform,
            loss=learner_config.loss,
            max_grad_norm=learner_config.update.max_grad_norm,
            recurrent=self.is_recurrent,
            online=self.q_network,
            target=self.target_network,
            optimizer=self.optimizer,
            device=device,
        )

        # Replay buffer (dual system: sequential for recurrent, standard/PER for feedforward)
        # TASK-005 Phase 3: Support PrioritizedReplayBuffer
        self.replay_buffer: ReplayBuffer | SequentialReplayBuffer | PrioritizedReplayBuffer
        self.current_episodes: list[EpisodeContainer] = []

        self.use_per = replay.type in ("prioritized", "sequential_prioritized")

        replay_capacity = self.learner_config.replay.capacity

        if self.is_recurrent:
            self.current_episodes = [self._new_episode_container() for _ in range(self.num_agents)]
        if replay_setup is not None:
            self.replay_buffer = self._new_replay(replay_setup, completed_episodes=0)
        elif self.is_recurrent:
            # Construction/inspection has no learner-only seed/horizon requirement.
            self.replay_buffer = SequentialReplayBuffer(capacity=replay_capacity, device=device, reward_layout=self._reward_layout)
        elif replay.type == "prioritized":
            self.replay_buffer = self._new_replay(self._compiled_replay_setup(0), completed_episodes=0)
        else:
            self.replay_buffer = ReplayBuffer(capacity=replay_capacity, device=device, reward_layout=self._reward_layout)

        # Training hyperparameters (configurable)
        if replay_setup is None:
            self.total_steps = 0
        else:
            self.total_steps = replay_setup.tick

        # Lane survival and completion state are cleared only by an explicit batch reset.
        self.episode_step_counts = torch.zeros(self.num_agents, dtype=torch.long, device=device)
        self.episode_completed = torch.zeros(self.num_agents, dtype=torch.bool, device=self.device)
        self.episode_completions: list[EpisodeCompletion | None] = [None for _ in range(self.num_agents)]
        self._clock_ledger = ClockLedger(vector_ticks=self.total_steps)
        self._clock_ledger_restore_unavailable = self.total_steps != 0
        self._accepted: Any = None
        self._activation: Any = None
        self._reset_stage: str | None = None
        self._reset_record: Any = None
        self._initial_reset: _InitialReset | None = None
        self._initial_decision: _InitialDecision | None = None
        self._prior_reading: _PopulationReading | None = None
        self._selection_frame: _SelectionFrame | None = None
        self._step_inspection: object | None = None
        self._population_issuer: Any = None
        self._empty_evidence: Any = None
        self._vector_steps: dict[PreparedVectorStep, _VectorStep] = {}
        self._vector_stage: str | None = None
        self._vector_step_progress: dict[str, Any] | None = None
        self._step_active = False
        self._failed_step = False
        self._returned_step: dict[str, Any] | None = None
        self._service_receipts: tuple[Any, ...] = ()
        self._checkpoint_revision = 0
        self._native_population_data: weakref.WeakKeyDictionary[NativePopulationData, dict[str, Any]] = weakref.WeakKeyDictionary()
        self._native_participant: Any = None
        self._preparing_checkpoint: Any = None
        self._pending_batch_commit: Any = None
        self._batch_commit_active = False
        self._batch_commit_progress: dict[str, Any] | None = None
        self._episode_participants: set[int] = set()
        self._batch_participants: dict[int, tuple[int, ...]] = {}
        self._parent_cadence: dict[str, Any] = {"schema": "parent-global-epsilon-cadence-v1", "last_committed": None}
        self._next_world_binding: tuple[tuple[str, ...], tuple[int, ...]] | None = None
        self._owned_episode: tuple[int, int, tuple[str, ...], tuple[int, ...]] | None = None
        self._owned_reset_pending = False
        self._begun_batch_ids: set[int] = set()
        # Identities below the latest committed batch are spent; their receipts are forgotten.
        self._spent_batch_floor = 0
        self._completed_outcomes: tuple[LaneOutcome, ...] = ()
        self._published_outcome_fingerprints: dict[tuple[int, int], str] = {}
        self._published_events: dict[tuple[int, int], LaneOutcome] = {}
        self._committed_outcomes: dict[tuple[int, int], str] = {}
        self._committed_batches: set[int] = set()
        self._episode_reward_rows: torch.Tensor | None = None
        self._episode_entropies = torch.zeros(self.num_agents, dtype=torch.float64)
        self._episode_entropy_present = torch.zeros(self.num_agents, dtype=torch.bool)

        # Current state
        self.current_obs = torch.zeros((self.num_agents, obs_dim), dtype=torch.float32, device=device)
        self.current_epsilons = torch.zeros(self.num_agents, dtype=torch.float32, device=device)

        # Rollout memory is population-owned; the network holds no state.
        self.rollout_hidden: tuple[torch.Tensor, torch.Tensor] | None = None
        if self.is_recurrent:
            recurrent_network = cast(QNetwork, self.q_network)
            self.rollout_hidden = recurrent_network.initial_hidden(self.num_agents, self.device)
        # Q-values recorded by the action selectors (read by the live-inference display).
        self.last_selected_q_values: torch.Tensor | None = None
        self._replay_setup = replay_setup
        self._last_readiness: ReplayReadiness | None = None
        self._practice_stage = 0
        #: A level with a practice plan has no stage until its launch installs one.
        self._practice_installed = env.level.practice_program is None
        self._replay_was_loaded = False
        self._constructor_replay: ReplayStorage | None
        self._constructor_replay_state: dict[str, Any] | None
        self._bound_replay: ReplayStorage | None
        if replay_setup is None:
            self._constructor_replay = self.replay_buffer
            self._constructor_replay_state = copy.deepcopy(self.replay_buffer.serialize())
            self._bound_replay = None
        else:
            self._constructor_replay = None
            self._constructor_replay_state = None
            self._bound_replay = self.replay_buffer
        self._flat_per_installation = self._flat_per_storage_identity(self.replay_buffer)
        self._last_beta_tick = self.total_steps

    def _new_replay(self, setup: _ReplaySetup, *, completed_episodes: int) -> ReplayStorage:
        """Build offside; callers install only after all required validation succeeds.

        PER anneals by completed batch episodes against the declared batch episode count.
        """
        replay = self.learner_config.replay
        policy = setup.policy
        if replay.type == "sequential_prioritized":
            assert policy.type == "sequential_prioritized"
            return SequentialReplayBuffer.for_prioritized_replay(
                replay.capacity,
                self.device,
                options=policy,
                action_dim=self.action_dim,
                legality_mode="captured",
                alpha=replay.priority_alpha,
                beta=replay.priority_beta,
                beta_annealing=replay.priority_beta_annealing,
                beta_episode_horizon=setup.horizon,
                completed_episodes=completed_episodes,
                rng=setup.rng,
                origin="authored",
                reward_layout=self._reward_layout,
            )
        if replay.type == "sequential_uniform":
            assert policy.type == "sequential_uniform"
            return SequentialReplayBuffer.for_replay(
                replay.capacity,
                self.device,
                options=policy,
                action_dim=self.action_dim,
                legality_mode="captured",
                reward_layout=self._reward_layout,
            )
        if replay.type == "prioritized":
            return PrioritizedReplayBuffer(
                replay.capacity,
                replay.priority_alpha,
                replay.priority_beta,
                replay.priority_beta_annealing,
                self.device,
                sampling_mode=replay.sampling_mode,
                rng=setup.rng,
                reward_layout=self._reward_layout,
            )
        return ReplayBuffer(replay.capacity, self.device, reward_layout=self._reward_layout)

    def _compiled_replay_setup(self, tick: int) -> _ReplaySetup:
        return _ReplaySetup.create(self.learner_config.replay, self.run_config, tick)

    @classmethod
    def _same_replay_state(cls, left: object, right: object) -> bool:
        if isinstance(left, torch.Tensor):
            return isinstance(right, torch.Tensor) and left.dtype == right.dtype and left.shape == right.shape and torch.equal(left, right)
        if isinstance(left, np.ndarray):
            return isinstance(right, np.ndarray) and np.array_equal(left, right)
        if isinstance(left, Mapping):
            return (
                isinstance(right, Mapping)
                and left.keys() == right.keys()
                and all(cls._same_replay_state(v, right[k]) for k, v in left.items())
            )
        if isinstance(left, (tuple, list)):
            return (
                isinstance(right, (tuple, list))
                and type(left) is type(right)
                and len(left) == len(right)
                and all(cls._same_replay_state(a, b) for a, b in zip(left, right, strict=True))
            )
        return bool(left == right)

    def _require_current_replay_format(self, state: Mapping[str, Any]) -> None:
        kind, version = _CURRENT_REPLAY_FORMATS[self.learner_config.replay.type]
        if (
            not isinstance(state, Mapping)
            or state.get("replay_kind") != kind
            or type(state.get("format_version")) is not int
            or state["format_version"] != version
        ):
            raise ValueError(f"Native replay requires replay_kind {kind!r} and format_version {version} for the receiving learner")

    def _validate_replay_binding(self, buffer: ReplayStorage, setup: _ReplaySetup, state: Mapping[str, Any]) -> None:
        self._require_current_replay_format(state)
        if buffer.reward_layout != self._reward_layout or state["reward_layout"] != self._reward_layout.describe():
            raise ValueError("Installed replay reward layout differs from the selected compiled reward program")
        if state["capacity"] != self.learner_config.replay.capacity:
            raise ValueError("Installed replay capacity disagrees with the declared replay configuration")
        if self.is_recurrent:
            if not isinstance(buffer, SequentialReplayBuffer):
                raise ValueError("Learning requires qualified captured sequential replay")
            if (
                state["replay_options"] != setup.policy.model_dump()
                or state["action_dim"] != self.action_dim
                or state["legality_mode"] != "captured"
            ):
                raise ValueError("Installed sequential replay policy/action geometry disagrees with the learner")
            priority = state.get("priority_state")
            if self.use_per != (priority is not None):
                raise ValueError("Installed sequential replay prioritization disagrees with the declared replay configuration")
            if priority is not None:
                episodes = self._clock_ledger.completed_batch_episodes
                if priority["completed_episodes"] != episodes or priority["beta_episode_horizon"] != setup.horizon:
                    raise ValueError("Installed sequential replay episode clock/horizon disagrees with the restored population")
                self._validate_per_configuration(priority)
        else:
            if self.use_per != isinstance(buffer, PrioritizedReplayBuffer) or isinstance(buffer, SequentialReplayBuffer):
                raise ValueError("Installed flat replay kind disagrees with the declared replay configuration")
            if buffer.retained_transitions and state.get("action_dim") is None:
                raise HistoricalLegalityUnavailable("Unknown successor legality cannot enter compiled-world learning")
            if self.use_per:
                replay = self.learner_config.replay
                assert replay.type == "prioritized"
                if state["sampling_mode"] != replay.sampling_mode:
                    raise ValueError("Installed flat replay sampler mode disagrees with the learner")
                self._validate_per_configuration(state)

    def _validate_per_configuration(self, state: Mapping[str, Any]) -> None:
        replay = self.learner_config.replay
        assert replay.type in ("prioritized", "sequential_prioritized")
        if (state["alpha"], state["beta_initial"], state["beta_annealing"]) != (
            replay.priority_alpha,
            replay.priority_beta,
            replay.priority_beta_annealing,
        ):
            raise ValueError("Installed replay PER configuration disagrees with the declared replay configuration")

    @staticmethod
    def _flat_per_storage_identity(replay: ReplayStorage) -> object | None:
        if isinstance(replay, PrioritizedReplayBuffer):
            return replay.installation_identity
        return None

    def _pristine_constructor_replay(self, state: Mapping[str, Any]) -> bool:
        return (
            self.replay_buffer is self._constructor_replay
            and not self._replay_was_loaded
            and self.total_steps == 0
            and self.training_step_counter == 0
            and self._same_replay_state(state, self._constructor_replay_state)
            and self._flat_per_storage_identity(self.replay_buffer) is self._flat_per_installation
        )

    def _restored_replay_setup(self, state: Mapping[str, Any], tick: int) -> _ReplaySetup:
        if self._replay_setup is None:
            setup = self._compiled_replay_setup(tick)
        else:
            setup = replace(self._replay_setup, tick=tick)
        replay = self.learner_config.replay
        if replay.type == "prioritized" and state["replay_buffer"]["sampling_mode"] != replay.sampling_mode:
            raise ValueError("Restored flat replay sampler mode disagrees with the learner")
        return setup

    def _bind_training(self) -> None:
        """Adopt installed state; only a genuinely pristine constructor buffer is fresh."""
        if self.total_steps < self._last_beta_tick:
            raise ValueError("Population vector tick cannot rewind during ordinary learning")
        if self._bound_replay is self.replay_buffer:
            return
        if self._replay_setup is not None:
            setup = replace(self._replay_setup, tick=self.total_steps)
        else:
            setup = self._compiled_replay_setup(self.total_steps)
        buffer = self.replay_buffer
        state = buffer.serialize()
        pristine = self._pristine_constructor_replay(state)
        if pristine and self.is_recurrent:
            candidate = self._new_replay(setup, completed_episodes=self._clock_ledger.completed_batch_episodes)
            buffer, state = candidate, candidate.serialize()
        elif self.is_recurrent and isinstance(buffer, SequentialReplayBuffer):
            if self.use_per and state.get("format_version") == SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION:
                sequential = cast(
                    SequentialReplayBuffer, self._new_replay(setup, completed_episodes=self._clock_ledger.completed_batch_episodes)
                )
                sequential.initialize_from_uniform_replay(buffer, lineage=None)
                buffer, state = sequential, sequential.serialize()
        self._validate_replay_binding(buffer, setup, state)
        self.replay_buffer = buffer
        if pristine:
            self._flat_per_installation = self._flat_per_storage_identity(self.replay_buffer)
        else:
            self._flat_per_installation = None
        self._replay_setup = setup
        self._bound_replay = buffer
        self._last_beta_tick = self.total_steps
        self._constructor_replay = None
        self._constructor_replay_state = None

    def _pace_replay(self) -> None:
        if self.total_steps < self._last_beta_tick:
            raise ValueError("Population vector tick cannot rewind")
        assert self._replay_setup is not None
        self._anneal_beta()
        self._last_beta_tick = self.total_steps

    def _anneal_beta(self) -> None:
        """Beta follows realised progress: completed batch episodes over the declared batch episode count."""
        if not self.use_per or self._replay_setup is None or self._bound_replay is not self.replay_buffer:
            return
        episodes = self._clock_ledger.completed_batch_episodes
        if self.is_recurrent:
            cast(SequentialReplayBuffer, self.replay_buffer).set_completed_episodes(episodes)
        else:
            cast(PrioritizedReplayBuffer, self.replay_buffer).anneal_beta(self._replay_setup.horizon, episodes)

    def _replay_request(self) -> ReplayRequest:
        assert self._replay_setup is not None
        policy = self._replay_setup.policy
        replay = self.learner_config.replay
        if replay.type == "sequential_uniform" or replay.type == "sequential_prioritized":
            assert policy.type == replay.type and (policy.type == "sequential_uniform" or policy.type == "sequential_prioritized")
            sequence_length = self.learner_config.update.sequence_length
            assert sequence_length is not None
            return SequentialReplayRequest(replay.batch_size, replay.min_size, sequence_length, policy)
        assert policy.type == "uniform" or policy.type == "prioritized"
        return FlatReplayRequest(replay.batch_size, replay.min_size, policy)

    def _learn(self) -> None:
        request = self._replay_request()
        readiness = self.replay_buffer.readiness(request)
        if not readiness.ready:
            if readiness != self._last_readiness:
                _logger.info(
                    "Replay not ready: %s (retained=%d, eligible=%d, sampleable=%d)",
                    readiness.reason,
                    readiness.retained_transitions,
                    readiness.eligible_transitions,
                    readiness.sampleable_units,
                )
            self._last_readiness = readiness
            self._record_replay(readiness, None)
            return
        self._last_readiness = readiness
        batch = self.replay_buffer.sample_batch(request, lineage=None)
        self.q_network.train()
        self.target_network.eval()
        try:
            self._update(batch)
        finally:
            self.q_network.eval()
        self._record_replay(readiness, batch)

    def _record_replay(self, readiness: ReplayReadiness, batch: ReplayBatch | None) -> None:
        """Host readings of the replay at this training tick; PER adds the sampled batch's weights."""
        stats = self.replay_buffer.stats()
        readings: dict[str, int | float] = {
            "Size": stats["size"],
            "Occupancy": stats["occupancy_ratio"],
            "Eligible": readiness.eligible_transitions,
            "Sampleable": readiness.sampleable_units,
            "Ready": int(readiness.ready),
        }
        if "num_episodes" in stats:
            readings["Episodes"] = stats["num_episodes"]
        for name, key in (("Beta", "beta"), ("Max_Priority", "max_priority"), ("Priority_Mean", "priority_mean")):
            if key in stats:
                readings[name] = stats[key]
        previous = self._episode_telemetry.replay
        replay = ReplayTelemetry(
            readings=MappingProxyType(readings),
            weight_sum=previous.weight_sum,
            weight_min=previous.weight_min,
            draw_ratio_sum=previous.draw_ratio_sum,
            sampled_updates=previous.sampled_updates,
        )
        if batch is not None and self.use_per:
            sampling = batch.sampling
            weights = sampling.weights
            low = float(weights.min())
            replay = replace(
                replay,
                weight_sum=replay.weight_sum + float(weights.mean()),
                weight_min=low if replay.weight_min is None else min(replay.weight_min, low),
                draw_ratio_sum=replay.draw_ratio_sum + float((sampling.conditional_draw_probabilities * sampling.population_size).mean()),
                sampled_updates=replay.sampled_updates + 1,
            )
        self._episode_telemetry = replace(self._episode_telemetry, replay=replay)

    @property
    def episode_telemetry(self) -> EpisodeTelemetry:
        """This batch episode's telemetry so far: an immutable value, safe to keep as a snapshot."""
        return self._episode_telemetry

    def finish_episode_telemetry(self) -> None:
        """Token-set diagnostics on this episode's last learner batch, with the networks the episode left.

        Called once the batch episode is committed. Both networks are in eval mode outside an
        update and the token encoder has no dropout, so this reads no RNG; it changes no state
        but the episode's telemetry value.
        """
        batch = self._last_learner_batch
        if not self.is_token_native or batch is None:
            return
        observations, successors = batch.observations, batch.next_observations
        if observations.dim() == 3:
            real = torch.arange(observations.shape[1], device=observations.device)[None, :] < batch.lengths[:, None]
            observations, successors = observations[real], successors[real]
        online, target = cast(QNetwork, self.q_network), cast(QNetwork, self.target_network)
        with torch.no_grad():
            pooled_online = online.pooled_embedding(observations)
            pooled_target = target.pooled_embedding(observations)
            cosine = torch.nn.functional.cosine_similarity(pooled_online, pooled_target, dim=-1, eps=1e-8)
            encoder = online.token_set_encoder
            flips = (encoder.presence(observations) ^ encoder.presence(successors)).sum(dim=1)
            token = {
                "Pooled_Norm": pooled_online.norm(dim=-1).mean().double(),
                "Online_Target_Cosine": cosine.mean().double(),
                "Presence_Flips_Mean": flips.double().mean(),
            }
        self._episode_telemetry = replace(self._episode_telemetry, token=MappingProxyType(token))

    def _update(self, batch: ReplayBatch) -> None:
        update = self._learner.update(batch, parameter_updates=self._optimizer_parameter_updates)
        self._last_learner_batch = batch
        self._optimizer_parameter_updates = update.parameter_updates
        self.training_step_counter += 1
        self._clock_ledger = self._clock_ledger.advance(optimizer_updates=1)
        if self.scheduler is not None:
            self.scheduler.step()
        synced = self._learner.sync_target(updates=self.training_step_counter)
        self.last_td_error = update.td_mean
        self.last_training_step = self.total_steps
        learner = self._episode_telemetry.learner.record(
            update.stat_fields, update.stats, target_synced=synced, learning_rate=float(self.optimizer.param_groups[0]["lr"])
        )
        self._episode_telemetry = self._episode_telemetry.with_learner(learner)
        if self.use_per:
            if self.is_recurrent:
                cast(SequentialReplayBuffer, self.replay_buffer).update_priorities(batch.unit_ids, update.errors, loss_mask=batch.loss_mask)
            else:
                handles = batch.unit_ids.detach().cpu().numpy().astype(np.int64, copy=True)
                cast(PrioritizedReplayBuffer, self.replay_buffer).update_unit_priorities(handles, update.errors)

    @property
    def practice_stage(self) -> int:
        """The stage recorded on examples collected now."""
        return self._practice_stage

    def _require_practice_boundary(self) -> None:
        """Every collected row must already be in replay, so none can take a later stage than its own."""
        self._require_operation_idle()
        if self._failed_step or self._pending_batch_commit is not None or self._vector_steps or self._owned_reset_pending:
            raise RuntimeError("Practice can change only between batches, with no pending or failed population work")
        if bool(((self.episode_step_counts > 0) & ~self.episode_completed).any()):
            raise RuntimeError("Practice can change only between batches. Complete the current episode first")

    def apply_practice_change(
        self,
        *,
        active_stage: int,
        eligible: tuple[bool, ...] | None,
        priority_rule: PriorityRule | None,
        keep_reward_scale: bool | None,
    ) -> None:
        """Move the learner to another stage once, or leave all of its state unchanged and explain why not.

        ``priority_rule`` is null exactly when replay has no priorities. ``keep_reward_scale`` is null
        exactly when the reward transform keeps no history.
        """
        self._require_practice_boundary()
        self._check_practice_stage(active_stage, eligible)
        if active_stage == self._practice_stage:
            raise ValueError(f"Practice stage {active_stage} is already active, so its change has been applied")
        if (priority_rule is not None) != self.use_per:
            raise ValueError("A practice change needs a priority rule exactly when replay keeps priorities")
        if (keep_reward_scale is not None) != (self._learner.reward_scale is not None):
            raise ValueError("A practice change needs keep_reward_scale exactly when the reward transform keeps a running scale")
        if keep_reward_scale is not None and type(keep_reward_scale) is not bool:
            raise ValueError("keep_reward_scale must be a bool")
        self._bind_training()
        replay = self.replay_buffer
        previous = replay.eligible_stages
        replay.set_eligible_stages(eligible)
        if priority_rule is not None:
            assert not isinstance(replay, ReplayBuffer)
            try:
                replay.remap_priorities(priority_rule, active_stage=active_stage)
            except BaseException:
                replay.set_eligible_stages(previous)
                raise
        if keep_reward_scale is False:
            self._learner.restart_reward_scale(updates=self.training_step_counter)
        self._practice_stage = active_stage
        self._checkpoint_revision += 1

    def restore_practice(self, *, active_stage: int, eligible: tuple[bool, ...] | None) -> None:
        """Reinstate the stage in force at a loaded checkpoint, or the first stage of a new run.

        The saved priorities and reward scale already include every earlier change, so neither moves here.
        """
        self._require_practice_boundary()
        self._check_practice_stage(active_stage, eligible)
        self._bind_training()
        self.replay_buffer.set_eligible_stages(eligible)
        self._practice_stage = active_stage
        self._practice_installed = True
        self._checkpoint_revision += 1

    @staticmethod
    def _check_practice_stage(active_stage: int, eligible: tuple[bool, ...] | None) -> None:
        stage, table = check_stage(active_stage, "active_stage"), check_eligible_stages(eligible)
        if table is not None and stage >= len(table):
            raise ValueError(f"active_stage {stage} is outside the {len(table)} stage(s) of the eligibility table")

    def zero_update_diagnosis(self) -> str:
        """Explain what prevented an optimizer update and which declarations can change it."""
        ticks = self._clock_ledger.vector_ticks
        frequency = self.learner_config.update.train_frequency
        if ticks < frequency:
            return (
                f"no training tick was reached ({ticks} actual vector ticks, train_frequency={frequency}). "
                "Lower learner.update.train_frequency or increase the actual rollout time"
            )

        request = self._replay_request()
        readiness = self.replay_buffer.readiness(request)
        last_tick = ticks - ticks % frequency
        if readiness.ready:
            admission = ""
            if self.is_recurrent:
                admission = " Recurrent episodes enter replay after learning on their ending tick."
            return (
                f"replay became ready only after the last training tick ({last_tick}).{admission} "
                "Increase run.identity.episodes to allow another training tick after replay becomes ready"
            )

        observed = "at shutdown"
        if self._last_readiness is not None:
            readiness, observed = self._last_readiness, f"at the last training tick ({last_tick})"
        reason, retained, eligible = readiness.reason, readiness.retained_transitions, readiness.eligible_transitions
        restricted = ""
        if eligible < retained:
            restricted = f"eligible={eligible}, "
        enough = retained >= max(request.min_transitions, request.batch_size)
        if reason == "no_eligible_examples" or (restricted and enough and reason != "window_unavailable"):
            advice = (
                f"The replay eligibility rule excludes {retained - eligible} retained example(s) collected in other practice stages. "
                "Admit them in the rule, or practise longer in the eligible stages before the last training tick"
            )
        elif reason == "window_unavailable":
            advice = "Shorten learner.update.sequence_length or let episodes survive long enough to supply a full window"
        elif reason == "batch_unavailable":
            advice = "Lower learner.replay.batch_size or collect more sampleable replay before the last training tick"
        else:
            advice = "Lower learner.replay.min_size or collect more eligible replay before the last training tick"
        return (
            f"replay {reason} {observed} (retained={retained}, {restricted}sampleable={readiness.sampleable_units}, "
            f"min_size={request.min_transitions}, batch_size={request.batch_size}). {advice}"
        )

    def _require_operation_idle(self) -> None:
        if (
            self._step_active
            or self._selection_frame is not None
            or self._initial_reset is not None
            or self._step_inspection is not None
            or self._preparing_checkpoint is not None
            or self._batch_commit_active
        ):
            raise RuntimeError("Reentrant population operation")

    def _quarantine_participation(self, error: Exception) -> None:
        self._failed_step, self._activation = True, None
        if self._accepted is not None:
            try:
                self.env.abandon_episode(accepted=self._accepted, reason="runtime_failure")
            except Exception as cleanup:
                error.add_note(f"Population integrity quarantine: {cleanup!r}")

    @staticmethod
    def _same_reading(value: Any, owned: torch.Tensor) -> bool:
        return (
            isinstance(value, torch.Tensor)
            and value.layout == torch.strided
            and value.dtype == owned.dtype
            and value.device == owned.device
            and value.shape == owned.shape
            and torch.equal(value, owned)
        )

    def _copy_reading(self, *, accepted: Any, observation: torch.Tensor, action_masks: torch.Tensor | None) -> _PopulationReading:
        return _PopulationReading(
            accepted,
            self.total_steps,
            observation.detach().clone(),
            self.env.dones.detach().clone(),
            self.env.step_counts.detach().clone(),
            self.episode_completed.detach().clone(),
            self.episode_step_counts.detach().clone(),
            None if action_masks is None else action_masks.detach().clone(),
        )

    def _parent_reading_matches(self, reading: _PopulationReading) -> bool:
        return all(
            self._same_reading(value, owned)
            for value, owned in (
                (self.current_obs, reading.observation),
                (self.episode_completed, reading.completed),
                (self.episode_step_counts, reading.counts),
            )
        )

    def _check_owned_state(self) -> _PopulationReading:
        decision, prior = self._initial_decision, self._prior_reading
        if (
            decision is None
            or prior is None
            or self._accepted is not decision.accepted
            or self._reset_record is not decision.reset
            or prior.accepted is not decision.accepted
            or prior.vector_tick != self.total_steps
            or prior.action_masks is None
        ):
            missing = RuntimeError("Owned episode lacks its genuine sealed population reading")
            self._quarantine_participation(missing)
            raise missing
        retired_rows = torch.nonzero(decision.retired, as_tuple=False).flatten().tolist()
        healthy = (
            self._parent_reading_matches(prior)
            and self._same_reading(self.env.dones, prior.env_dones)
            and self._same_reading(self.env.step_counts, prior.env_counts)
            and all(
                bool(self.episode_completed[row])
                and int(self.episode_step_counts[row]) == 0
                and self.episode_completions[row] is None
                and row not in self._episode_participants
                and not bool(self._episode_entropy_present[row])
                and (not self.is_recurrent or not self.current_episodes[row]["observations"])
                for row in retired_rows
            )
        )
        if not healthy:
            error = ValueError("Population state changed outside its owned transition boundary")
            if isinstance(self.current_obs, torch.Tensor) and self.current_obs.device != prior.observation.device:
                error.add_note(
                    f"Observation tensor on {self.current_obs.device} but the accepted observation is on {prior.observation.device}"
                )
            self._quarantine_participation(error)
            raise error
        return prior

    def _validate_owned_training(self) -> _PopulationReading:
        prior = self._check_owned_state()
        assert self._initial_decision is not None
        try:
            self.env.validate_initial_participation(
                accepted=prior.accepted, participation=self._initial_decision.participation, predecessor=prior.observation
            )
        except Exception:
            if self.env.world_phase == "quarantined":
                self._failed_step, self._activation = True, None
            raise
        self._check_owned_state()
        return prior

    def _validate_owned_reading(self) -> _PopulationReading:
        prior = self._check_owned_state()
        assert self._initial_decision is not None
        try:
            self.env.validate_initial_participation_reading(
                accepted=prior.accepted, participation=self._initial_decision.participation, predecessor=prior.observation
            )
        except Exception:
            if self.env.world_phase == "quarantined":
                self._failed_step, self._activation = True, None
            raise
        self._check_owned_state()
        return prior

    def _begin_selection(self) -> _SelectionFrame:
        self._require_operation_idle()
        if self._failed_step or self._pending_batch_commit is not None or self._vector_steps or self._owned_reset_pending:
            raise RuntimeError("Pending or failed population work cannot select actions")
        if self._accepted is not None or self._initial_decision is not None or self._reset_record is not None:
            self._check_owned_state()
        frame = _SelectionFrame(
            self._accepted,
            self._reset_record,
            self._initial_decision,
            self._prior_reading,
            self._checkpoint_revision,
            self.current_obs.detach().clone(),
            self.episode_completed.detach().clone(),
            self.episode_step_counts.detach().clone(),
            self.env.world_phase,
        )
        self._selection_frame = frame
        try:
            self._revalidate_selection(frame)
            frame = replace(frame, revision=frame.revision + 1)
            self._checkpoint_revision = frame.revision
            self._selection_frame = frame
            return frame
        except Exception:
            if self._selection_frame is frame:
                self._selection_frame = None
            raise

    def _selection_changed(self, frame: _SelectionFrame) -> bool:
        return (
            self._selection_frame is not frame
            or self._checkpoint_revision != frame.revision
            or self._accepted is not frame.accepted
            or self._reset_record is not frame.reset
            or self._initial_decision is not frame.decision
            or self._prior_reading is not frame.prior
            or self._owned_reset_pending
            or self._failed_step
            or self.env.world_phase != frame.env_phase
            or not self._same_reading(self.current_obs, frame.observation)
            or not self._same_reading(self.episode_completed, frame.completed)
            or not self._same_reading(self.episode_step_counts, frame.counts)
        )

    def _revalidate_selection(self, frame: _SelectionFrame) -> None:
        if not self._selection_changed(frame) and frame.decision is not None:
            self._validate_owned_reading()
        if self._selection_changed(frame):
            error = ValueError("Selection callback changed retained population custody")
            self._quarantine_participation(error)
            raise error

    def _check_selection_exception(self, frame: _SelectionFrame, error: Exception) -> None:
        try:
            self._revalidate_selection(frame)
        except Exception as invalid:
            error.add_note(f"Selection failure could not certify retained owner state: {invalid!r}")
            if not self._failed_step:
                self._quarantine_participation(error)

    def _prepare_initial_participation(self, work: _InitialReset) -> None:
        if self._initial_reset is not work or self._checkpoint_revision != work.revision:
            raise RuntimeError("Stale private reset preparation")
        work.intent = self._population_issuer.issue(
            kind="initial_participation_intent",
            payload=dict(
                accepted=work.record.accepted,
                world_ids=work.record.accepted.world_ids,
                retired_world_ids=work.retired_world_ids,
                population_revision=work.revision,
            ),
        )
        work.prepared = self.env.prepare_initial_participation(accepted=work.record.accepted, intent=work.intent)
        observation, masks = work.prepared.observation, work.prepared.action_masks
        if (
            not self._same_reading(observation, work.before.observation)
            or not self._parent_reading_matches(work.before)
            or masks.layout != torch.strided
            or masks.shape != (self.num_agents, self.action_dim)
            or masks.dtype != torch.bool
            or masks.device != self.device
            or work.prepared.retired_world_ids != work.retired_world_ids
        ):
            raise ValueError("Prepared initial participation changed reset readings or selected geometry")
        retired = torch.tensor(
            [world in work.retired_world_ids for world in work.record.accepted.world_ids], dtype=torch.bool, device=self.device
        )
        if bool(masks[retired].any()) or bool((~retired & ~masks.any(dim=1)).any()):
            raise ValueError("Prepared masks disagree with the initial participation decision")
        work.observation, work.completed = observation, retired.clone()
        work.decision = _InitialDecision(work.record.accepted, work.record, work.retired_world_ids, retired.clone(), None)
        work.candidate = _PopulationReading(
            work.record.accepted,
            self.total_steps,
            observation.detach().clone(),
            retired.clone(),
            work.before.env_counts.clone(),
            retired.clone(),
            work.before.counts.clone(),
            masks.detach().clone(),
        )
        work.ready = self._population_issuer.issue(
            kind="initial_participation_ready",
            payload=dict(accepted=work.record.accepted, intent=work.intent, prepared=work.prepared, population_revision=work.revision),
        )

    def _publish_initial_participation(self, work: _InitialReset) -> None:
        decision, candidate = work.decision, work.candidate
        if (
            self._initial_reset is not work
            or decision is None
            or candidate is None
            or self._checkpoint_revision != work.revision
            or not self._parent_reading_matches(work.before)
            or not self._same_reading(self.env.dones, work.before.env_dones)
            or not self._same_reading(self.env.step_counts, work.before.env_counts)
            or self._vector_steps
            or self._completed_outcomes
            or self._episode_participants
            or any(value is not None for value in self.episode_completions)
            or bool(self._episode_entropy_present.any())
            or any(episode["observations"] for episode in self.current_episodes)
        ):
            raise ValueError("Population reset changed before initial participation publication")
        result = self.env.commit_initial_participation(prepared=work.prepared, population_ready=work.ready)
        # Assignment-only paired suffix: no clone, callback, receipt, validation or allocation.
        decision.participation = result
        self.current_obs = work.observation
        self.episode_completed = work.completed
        self._initial_decision = decision
        self._prior_reading = candidate
        self._checkpoint_revision = work.next_revision
        self._initial_reset = None
        self._reset_stage = "finalizing"

    def reset(self, *, reservation: Any, retired_world_ids: tuple[str, ...]) -> tuple[Any, Any]:
        """Reset all environments and state."""
        from townlet.environment.vectorized_env import WorldReceiptIssuer

        self._require_operation_idle()
        if self._step_active or self._failed_step or self._preparing_checkpoint is not None or self._pending_batch_commit is not None:
            raise RuntimeError("A running or failed population attempt requires healthy boundary recovery")
        if self._vector_steps:
            raise RuntimeError("Resolve the pending vector step before reset")
        pending = (self.episode_step_counts > 0) & ~self.episode_completed
        if bool(pending.any()):
            raise RuntimeError("Complete pending lanes with an explicit stop reason before reset")
        binding = self._owned_episode
        if binding is None or (reservation.batch_episode, reservation.world_ids, reservation.world_episode_seqs) != (
            binding[0],
            binding[2],
            binding[3],
        ):
            raise ValueError("Reset reservation must match the explicitly begun population episode")
        if (
            type(retired_world_ids) is not tuple
            or any(type(world) is not str or not world for world in retired_world_ids)
            or len(set(retired_world_ids)) != len(retired_world_ids)
            or tuple(world for world in binding[2] if world in retired_world_ids) != retired_world_ids
        ):
            raise ValueError("Retired world IDs must be an exact ordered unique subset of the bound roster")
        if (
            self._reset_record is not None
            and self._reset_record.accepted is self._accepted
            and (self._accepted.batch_episode, self._accepted.world_ids, self._accepted.world_episode_seqs)
            == (binding[0], binding[2], binding[3])
        ):
            self._validate_owned_reading()
            if self._initial_decision is None or retired_world_ids != self._initial_decision.retired_world_ids:
                raise ValueError("An accepted reset cannot change its sealed initial decision")
        previous_stage = self._reset_stage
        self._reset_stage, self._step_active = "preparing", True
        record = None
        try:
            record = self.env.reset(reservation=reservation)
            self._reset_record = record
            if record.accepted is self._accepted:
                if previous_stage != "completed" or self._activation is None:
                    raise RuntimeError("Accepted reset has no completed population preparation")
                self._reset_stage = "completed"
                return record, self._activation
            observation = record.observation
            if (
                observation.layout != torch.strided
                or observation.shape != self.current_obs.shape
                or observation.dtype != torch.float32
                or observation.device != self.device
                or not bool(torch.isfinite(observation).all())
            ):
                raise ValueError("Reset observation disagrees with the selected population geometry")
            if self._population_issuer is None:
                self._population_issuer = WorldReceiptIssuer(owner=self)
            self.current_obs = observation.detach().clone()
            self._empty_evidence, self._vector_steps, self._vector_stage = None, {}, None
            self._episode_participants = set()
            self._checkpoint_revision += 1
            self.episode_step_counts.zero_()
            self.episode_completed.zero_()
            self.episode_completions = [None for _ in range(self.num_agents)]
            self._owned_reset_pending = False
            self._completed_outcomes = ()
            self._episode_reward_rows = torch.empty((binding[1], self.num_agents, 5), dtype=torch.float64, device=self.device)
            self._episode_entropies.zero_()
            self._episode_entropy_present.zero_()
            if self.is_recurrent:
                recurrent_network = cast(QNetwork, self.q_network)
                self.rollout_hidden = recurrent_network.initial_hidden(self.num_agents, self.device)
                self.current_episodes = [self._new_episode_container() for _ in range(self.num_agents)]
            for agent_idx in range(self.num_agents):
                self.runtime_registry.record_survival_time(agent_idx=agent_idx, steps=0)
            self._publish_exploration_metrics()
            self._sync_curriculum_metrics()
            before = self._copy_reading(accepted=record.accepted, observation=self.current_obs, action_masks=None)
            work = _InitialReset(
                record,
                retired_world_ids,
                self._checkpoint_revision,
                before,
                None,
                None,
                None,
                None,
                None,
                self.current_obs,
                self.episode_completed,
                self._checkpoint_revision + 1,
            )
            self._initial_reset = work
            self._prepare_initial_participation(work)
            self._publish_initial_participation(work)
            activation = self._population_issuer.issue(kind="activation", payload={"accepted": record.accepted})
            if (
                work.candidate is None
                or self._prior_reading is not work.candidate
                or self._initial_decision is not work.decision
                or self._reset_record is not record
                or self._checkpoint_revision != work.next_revision
                or self._failed_step
                or self._initial_reset is not None
                or self._reset_stage != "finalizing"
                or not self._step_active
                or not self._parent_reading_matches(work.candidate)
            ):
                raise ValueError("Activation finalization changed the paired population publication")
            assert work.decision is not None
            self.env.validate_initial_participation_reading(
                accepted=record.accepted, participation=work.decision.participation, predecessor=work.candidate.observation
            )
            if (
                work.candidate is None
                or work.decision is None
                or self._prior_reading is not work.candidate
                or self._initial_decision is not work.decision
                or self._reset_record is not record
                or self._checkpoint_revision != work.next_revision
                or self._failed_step
                or self._initial_reset is not None
                or self._reset_stage != "finalizing"
                or not self._step_active
                or not self._parent_reading_matches(work.candidate)
            ):
                raise ValueError("Final activation reading changed retained population publication")
            self._accepted, self._activation = record.accepted, activation
            self._reset_stage = "completed"
            return record, activation
        except Exception as error:
            self._reset_stage, self._failed_step, self._activation = "failed", True, None
            if record is not None:
                try:
                    self.env.abandon_episode(accepted=record.accepted, reason="runtime_failure")
                except Exception as quarantine_error:
                    error.add_note(f"Reset quarantine failed: {quarantine_error!r}")
            raise
        finally:
            self._initial_reset = None
            self._step_active = False

    def prepare_empty_episode_evidence(self, *, accepted: Any) -> Any:
        """Attest actual zero participation without completing or clearing any work."""
        self._require_operation_idle()
        self._check_owned_state()
        self.env.validate_accepted_episode(accepted=accepted)
        if self._pending_batch_commit is not None:
            raise RuntimeError("Resolve the pending batch commitment before another transition")
        if accepted is None or accepted is not self._accepted or self._population_issuer is None:
            raise ValueError("Empty evidence requires this population's actual activated acceptance")
        if self._step_active or self._failed_step or self._preparing_checkpoint is not None or self._vector_steps:
            raise RuntimeError("Running, failed or pending population work cannot attest an empty episode")
        if self._owned_reset_pending or bool((self.episode_step_counts != 0).any()) or bool((self.env.step_counts != 0).any()):
            raise RuntimeError("A participating or unprepared episode is not empty")
        if self._completed_outcomes or any(episode["observations"] for episode in self.current_episodes):
            raise RuntimeError("Owned outcomes or collected transitions prevent empty evidence")
        if self._vector_step_progress is not None and self._vector_step_progress["accepted_identity"] == self._accepted_identity(accepted):
            raise RuntimeError("An actual vector attempt is distinct from a zero-step empty episode")
        if self._empty_evidence is None:
            self._empty_evidence = self._population_issuer.issue(
                kind="empty_episode", payload={"accepted": accepted, "participated_world_ids": (), "events": ()}
            )
        return self._empty_evidence

    @property
    def vector_step_progress(self) -> dict[str, Any] | None:
        """Owned portable evidence; this reading never authenticates an execution."""
        return copy.deepcopy(self._vector_step_progress)

    @staticmethod
    def _accepted_identity(accepted: Any) -> dict[str, Any]:
        return dict(
            batch_episode=accepted.batch_episode, world_ids=list(accepted.world_ids), world_episode_seqs=list(accepted.world_episode_seqs)
        )

    def _step_record(
        self, *, accepted: Any, world_ids: tuple[str, ...], predecessor: torch.Tensor, actions: torch.Tensor, active_on_entry: torch.Tensor
    ) -> _VectorStep:
        if (
            self._preparing_checkpoint is not None
            or self._selection_frame is not None
            or self._initial_reset is not None
            or self._failed_step
            or self._owned_reset_pending
            or accepted is not self._accepted
            or accepted is None
        ):
            raise RuntimeError("Step requires this population's healthy accepted reset")
        self.env.validate_accepted_episode(accepted=accepted)
        self._validate_owned_training()
        if self._pending_batch_commit is not None:
            raise RuntimeError("Resolve the pending batch commitment before another transition")
        if (
            type(self.total_steps) is not int
            or self._clock_ledger_restore_unavailable
            or self._clock_ledger.vector_ticks != self.total_steps
        ):
            raise ValueError("Next step requires the authoritative complete parent vector position")
        if type(world_ids) is not tuple or world_ids != accepted.world_ids:
            raise ValueError("Step world order must equal the actual accepted binding")
        for value, shape, dtype in (
            (predecessor, (self.num_agents, self._obs_dim), torch.float32),
            (actions, (self.num_agents,), torch.int64),
            (active_on_entry, (self.num_agents,), torch.bool),
        ):
            if (
                not isinstance(value, torch.Tensor)
                or value.layout != torch.strided
                or value.shape != shape
                or value.dtype != dtype
                or value.device != self.device
            ):
                raise ValueError("Step tensors require exact selected geometry, dtype and device")
        if not bool(torch.isfinite(predecessor).all()) or not torch.equal(predecessor, self.current_obs):
            raise ValueError("Step predecessor must equal the population's previous returned observation")
        if not bool(((actions >= 0) & (actions < self.action_dim)).all()):
            raise ValueError("Step actions are outside the selected action vocabulary")
        if not torch.equal(active_on_entry, ~self.env.dones) or bool((active_on_entry & self.episode_completed).any()):
            raise ValueError("Step activity disagrees with actual ENV/population entry state")
        return _VectorStep(
            self.total_steps + 1,
            accepted,
            world_ids,
            predecessor.detach().clone(),
            actions.detach().clone(),
            active_on_entry.detach().clone(),
        )

    @staticmethod
    def _same_step(left: _VectorStep, right: _VectorStep) -> bool:
        return (
            left.vector_tick == right.vector_tick
            and left.accepted is right.accepted
            and left.world_ids == right.world_ids
            and all(
                torch.equal(a, b)
                for a, b in (
                    (left.predecessor, right.predecessor),
                    (left.actions, right.actions),
                    (left.active_on_entry, right.active_on_entry),
                )
            )
        )

    def prepare_vector_step(
        self, *, accepted: Any, world_ids: tuple[str, ...], predecessor: torch.Tensor, actions: torch.Tensor, active_on_entry: torch.Tensor
    ) -> PreparedVectorStep:
        """Own a pure candidate; equal pending preparation retains its issued identity."""
        self._require_operation_idle()
        inspection = object()
        self._step_inspection = inspection
        try:
            return self._prepare_vector_step(
                accepted=accepted, world_ids=world_ids, predecessor=predecessor, actions=actions, active_on_entry=active_on_entry
            )
        finally:
            if self._step_inspection is inspection:
                self._step_inspection = None

    def _prepare_vector_step(
        self, *, accepted: Any, world_ids: tuple[str, ...], predecessor: torch.Tensor, actions: torch.Tensor, active_on_entry: torch.Tensor
    ) -> PreparedVectorStep:
        record = self._step_record(
            accepted=accepted, world_ids=world_ids, predecessor=predecessor, actions=actions, active_on_entry=active_on_entry
        )
        if self._vector_steps:
            handle, pending = next(iter(self._vector_steps.items()))
            if self._vector_stage != "prepared" or not self._same_step(pending, record):
                raise ValueError("Pending step cannot be replaced or executed twice")
            return handle
        handle = PreparedVectorStep()
        self._vector_steps = {handle: record}
        self._vector_stage = "prepared"
        return handle

    def claim_vector_step(
        self,
        *,
        prepared: PreparedVectorStep,
        accepted: Any,
        world_ids: tuple[str, ...],
        predecessor: torch.Tensor,
        actions: torch.Tensor,
        active_on_entry: torch.Tensor,
    ) -> int:
        """Authenticate exactly one prephysics execution of an issued candidate."""
        if self._step_inspection is not None:
            raise RuntimeError("Reentrant population step inspection")
        inspection = object()
        self._step_inspection = inspection
        try:
            return self._claim_vector_step(
                prepared=prepared,
                accepted=accepted,
                world_ids=world_ids,
                predecessor=predecessor,
                actions=actions,
                active_on_entry=active_on_entry,
            )
        finally:
            if self._step_inspection is inspection:
                self._step_inspection = None

    def _claim_vector_step(
        self,
        *,
        prepared: PreparedVectorStep,
        accepted: Any,
        world_ids: tuple[str, ...],
        predecessor: torch.Tensor,
        actions: torch.Tensor,
        active_on_entry: torch.Tensor,
    ) -> int:
        if type(prepared) is not PreparedVectorStep or prepared not in self._vector_steps or self._vector_stage != "prepared":
            raise ValueError("Foreign, consumed or already executing vector step")
        candidate = self._step_record(
            accepted=accepted, world_ids=world_ids, predecessor=predecessor, actions=actions, active_on_entry=active_on_entry
        )
        record = self._vector_steps[prepared]
        if not self._same_step(record, candidate):
            raise ValueError("Claim changed the owned vector step")
        participants = self._episode_participants | set(torch.nonzero(record.active_on_entry, as_tuple=False).flatten().tolist())
        self._episode_participants = participants
        self._vector_stage = "executing"
        return record.vector_tick

    # ------------------------------------------------------------------ #
    # Episode lifecycle helpers
    # ------------------------------------------------------------------ #
    @property
    def clock_ledger(self) -> ClockLedger:
        """Owned runtime clocks; historical checkpoints do not invent missing units."""
        if self._clock_ledger_restore_unavailable:
            raise RuntimeError("The loaded historical checkpoint has no complete clock ledger; native ledger restore is not available")
        return self._clock_ledger

    @property
    def completed_outcomes(self) -> tuple[LaneOutcome, ...]:
        """Independent owned readings of this explicitly begun episode's events."""
        # LaneOutcome construction clones its embedded DTO tensors. Each sink
        # receives its own readings and cannot mutate POP's canonical authority.
        return tuple(replace(event) for event in self._completed_outcomes)

    def bind_episode_worlds(self, *, world_ids: Sequence[str], world_episode_seqs: Sequence[int]) -> None:
        """Own actual caller identities, never infer them from row, batch or tick."""
        self._require_operation_idle()
        if self._failed_step or self._vector_steps:
            raise RuntimeError("Failed or pending population work cannot change world binding")
        if self._preparing_checkpoint is not None or self._step_active or self._pending_batch_commit is not None:
            raise RuntimeError("Reentrant population binding")
        ids, sequences = tuple(world_ids), tuple(world_episode_seqs)
        if len(ids) != self.num_agents or len(sequences) != self.num_agents:
            raise ValueError("World identity binding must contain exactly one entry per lane")
        if any(not isinstance(world, str) or not world.strip() for world in ids) or len(set(ids)) != len(ids):
            raise ValueError("World IDs must be unique concrete nonempty strings")
        if any(type(sequence) is not int or sequence < 0 for sequence in sequences):
            raise ValueError("World episode sequences must be explicit nonnegative integers")
        if self._owned_reset_pending or bool(((self.episode_step_counts > 0) & ~self.episode_completed).any()):
            raise RuntimeError("Complete the current episode before binding another episode")
        self._next_world_binding = ids, sequences
        self._checkpoint_revision += 1

    def begin_batch_episode(self, index: int, planned_horizon: int) -> None:
        """Pin fresh caller binding before the next population reset and rollout."""
        self._require_operation_idle()
        if self._failed_step or self._vector_steps:
            raise RuntimeError("Failed or pending population work cannot begin an episode")
        if self._preparing_checkpoint is not None or self._step_active or self._pending_batch_commit is not None:
            raise RuntimeError("Reentrant population episode entry")
        if type(index) is not int or index < 0 or type(planned_horizon) is not int or planned_horizon < 1:
            raise ValueError("Batch index/horizon must be nonnegative/positive integers")
        if self._next_world_binding is None:
            raise RuntimeError("Bind concrete world IDs and episode sequences before beginning each owned episode")
        if self._owned_reset_pending or bool(((self.episode_step_counts > 0) & ~self.episode_completed).any()):
            raise RuntimeError("Complete the current episode before beginning another episode")
        if index < self._spent_batch_floor or index in self._begun_batch_ids:
            raise ValueError("A batch episode identity cannot be reused")
        ids, sequences = self._next_world_binding
        self._owned_episode = index, planned_horizon, ids, sequences
        self._episode_telemetry = EMPTY_EPISODE_TELEMETRY
        self._last_learner_batch = None
        self._next_world_binding = None
        self._owned_reset_pending = True
        self._begun_batch_ids.add(index)
        self._checkpoint_revision += 1

    @staticmethod
    def _outcome_fingerprint(event: LaneOutcome) -> str:
        completion = event.outcome
        scalars = (
            event.batch_episode,
            event.planned_horizon,
            event.world_id,
            event.world_episode_seq,
            event.reward_total,
            event.reward_extrinsic,
            event.reward_intrinsic,
            event.reward_shaping,
            event.reward_adjustment,
            event.reward_composition,
            event.policy_entropy,
            event.progress_measure,
            event.progress_better,
            event.progress_value,
            completion.agent_idx,
            completion.reason,
            completion.terminal,
            completion.survival_time,
        )
        digest = hashlib.sha256(repr(scalars).encode("utf-8"))
        for reading in (completion.final_observation, completion.final_state):
            digest.update(str((reading.dtype, tuple(reading.shape))).encode("utf-8"))
            digest.update(reading.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    @property
    def batch_commit_progress(self) -> dict[str, Any] | None:
        """Owned completion custody, including an unresolved possibly mutating child call."""
        return copy.deepcopy(self._batch_commit_progress)

    def _retain_participant_roster(self) -> None:
        if self._owned_episode is None or self._accepted is None or self._owned_episode[0] != self._accepted.batch_episode:
            return
        participants = tuple(torch.nonzero(self.episode_step_counts > 0, as_tuple=False).flatten().tolist())
        if (
            participants
            and set(participants) == self._episode_participants
            and all(bool(self.episode_completed[lane]) for lane in participants)
            and all(bool(self.env.dones[lane]) for lane in range(self.num_agents) if lane not in participants)
        ):
            self._batch_participants[self._owned_episode[0]] = participants

    def _validate_episode_outcome_request(
        self, outcomes: Sequence[LaneOutcome]
    ) -> tuple[dict[tuple[int, int], str], tuple[tuple[tuple[int, int], bytes], ...]]:
        self._require_operation_idle()
        if (
            self._step_active
            or self._failed_step
            or self._preparing_checkpoint is not None
            or self._batch_commit_active
            or self._vector_steps
        ):
            raise RuntimeError("Cannot commit outcomes during running, pending or failed population work")
        incoming = tuple(outcomes)
        prepared: dict[tuple[int, int], str] = {}
        request_values: list[tuple[tuple[int, int], bytes]] = []
        for event in incoming:
            if not isinstance(event, LaneOutcome):
                raise ValueError("Only owned LaneOutcome events may be committed")
            identity = event.batch_episode, event.outcome.agent_idx
            fingerprint = self._outcome_fingerprint(event)
            expected = self._published_outcome_fingerprints.get(identity)
            if expected is None or fingerprint != expected or (identity in prepared and prepared[identity] != fingerprint):
                raise ValueError("Outcome was not published or its owned content changed")
            canonical = freeze_lane_outcome(event).payload
            if canonical != freeze_lane_outcome(self._published_events[identity]).payload:
                raise ValueError("Outcome canonical content differs from its actual publication")
            request_values.append((identity, canonical))
            prepared[identity] = fingerprint
        request = tuple(request_values)
        if self._pending_batch_commit is not None and request != self._pending_batch_commit["request"]:
            raise RuntimeError("Resolve the retained batch commitment before unrelated parent work")
        return prepared, request

    def validate_episode_outcomes(self, outcomes: Sequence[LaneOutcome]) -> None:
        """Preflight the current full boundary without claiming or publishing it."""
        incoming = tuple(outcomes)
        prepared, _ = self._validate_episode_outcome_request(incoming)
        accepted = self._accepted
        if accepted is None or self._owned_reset_pending:
            raise ValueError("Population completion requires its actual accepted batch")
        batch = accepted.batch_episode
        participants = self._batch_participants.get(batch, ())
        if not participants or len(incoming) != len(participants) or prepared.keys() != {(batch, lane) for lane in participants}:
            raise ValueError("Population completion requires the full current participant roster")
        if self._clock_ledger_restore_unavailable or self._clock_ledger.vector_ticks != self.total_steps:
            raise ValueError("Population completion requires the authoritative current clock ledger")

        if self._pending_batch_commit is None and batch not in self._committed_batches:
            last = self._parent_cadence["last_committed"]
            if last is not None and (batch <= last["batch_episode"] or self.exploration.epsilon != last["epsilon_after"]):
                raise ValueError("Population completion disagrees with the last acknowledged epsilon cadence")
            self._clock_ledger.advance(completed_batch_episodes=1)

    def commit_episode_outcomes(self, outcomes: Sequence[LaneOutcome]) -> None:
        """Publish learning once, then acknowledge the authenticated runtime cadence on equal retry."""
        prepared, request = self._validate_episode_outcome_request(outcomes)
        batches = {identity[0] for identity in prepared}
        self._committed_outcomes.update(prepared)
        self._retain_participant_roster()
        ordered_batches = sorted(batches)
        if self._pending_batch_commit is not None:
            pending_batch = self._pending_batch_commit["batch"]
            ordered_batches.sort(key=lambda batch: batch != pending_batch)
        for batch in ordered_batches:
            pending = self._pending_batch_commit
            if pending is None:
                participants = self._batch_participants.get(batch)
                if (
                    batch in self._committed_batches
                    or not participants
                    or not all((batch, lane) in self._committed_outcomes for lane in participants)
                ):
                    continue
                events = tuple(self._published_events[(batch, lane)] for lane in participants)
                content = tuple((item.payload.hex(), item.fingerprint) for item in map(freeze_lane_outcome, events))
                ledger = self._clock_ledger.advance(completed_batch_episodes=1)
                committed = self._committed_batches | {batch}
                pending = dict(batch=batch, events=events, content=content, request=request, before=self.exploration.epsilon, ledger=ledger)
                # The learning marker survives either side of the child mutation. Its distinct
                # pending receipt keeps the committed key eligible for acknowledgement on retry.
                self._pending_batch_commit = pending
                self._clock_ledger, self._committed_batches = ledger, committed
                self._anneal_beta()
                self._checkpoint_revision += 1
            self._batch_commit_progress = dict(batch_episode=batch, status="pending", last_reached_stage="runtime_in_progress")
            self._batch_commit_active = True
            try:
                self.exploration.commit_batch_episode(batch_episode=batch, outcomes=pending["events"])
                cadence = dict(
                    schema="parent-global-epsilon-cadence-v1",
                    last_committed=dict(
                        batch_episode=batch,
                        completion_content=pending["content"],
                        epsilon_before=pending["before"],
                        epsilon_after=self.exploration.epsilon,
                    ),
                )
                completed = dict(batch_episode=batch, status="completed", last_reached_stage="completed")
                self._parent_cadence, self._batch_commit_progress = cadence, completed
                self._pending_batch_commit = None
                self._forget_batches_before(batch)
            finally:
                self._batch_commit_active = False

    def _forget_batches_before(self, batch: int) -> None:
        """Bound publication receipts to the latest committed batch and anything newer.

        Equal-retry acknowledgement only ever concerns the latest committed batch, and an
        older identity is refused outright, so nothing here grows with episodes run.
        """
        self._spent_batch_floor = max(self._spent_batch_floor, batch)
        self._begun_batch_ids = {index for index in self._begun_batch_ids if index >= batch}
        self._committed_batches = {index for index in self._committed_batches if index >= batch}
        self._batch_participants = {index: lanes for index, lanes in self._batch_participants.items() if index >= batch}
        for receipts in (self._published_outcome_fingerprints, self._published_events, self._committed_outcomes):
            for identity in [identity for identity in receipts if identity[0] < batch]:
                del receipts[identity]

    def validate_committed_batch(self, *, batch_episode: int, outcomes: tuple[Any, ...]) -> None:
        content = tuple((item.payload.hex(), item.fingerprint) for item in map(freeze_lane_outcome, outcomes))
        pending = self._pending_batch_commit
        if (
            not self._batch_commit_active
            or pending is None
            or batch_episode not in self._committed_batches
            or self._clock_ledger is not pending["ledger"]
            or (pending["batch"], pending["content"]) != (batch_episode, content)
        ):
            raise ValueError("Global epsilon requires this population's retained complete batch")

    def validate_parent_cadence(self, *, cadence: Any, mode: str, accepted: Any, parent_restore: Any) -> None:
        if self._preparing_checkpoint is not None:
            expected, expected_mode, expected_parent = self._preparing_checkpoint
            if mode != expected_mode or parent_restore is not expected_parent or not self._same_replay_state(cadence, expected):
                raise ValueError("Prepared parent and runtime cadence disagree")
        elif not self._same_replay_state(cadence, self._parent_cadence):
            raise ValueError("Runtime cadence does not match actual parent commitment")
        if accepted is not None:
            self.env.validate_accepted_episode(accepted=accepted)
            if accepted is not self._accepted:
                raise ValueError("Cadence accepted identity differs from this parent")

    def _new_episode_container(self) -> EpisodeContainer:
        """Accumulate real transition rows until the recurrent episode closes."""
        return {
            "observations": [],
            "actions": [],
            "rewards": [],  # Delivered reward
            "reward_evidence": [],
            "dones": [],
            "next_observations": [],  # successor for the window-boundary bootstrap
            "next_action_masks": [],
            "legality_recorded": [],
        }

    # ------------------------------------------------------------------ #
    # Network building helper (POP-001 DRY)
    # ------------------------------------------------------------------ #
    def _build_network(
        self,
        brain_config: BrainConfig,
        obs_dim: int,
        action_dim: int,
        env: VectorizedHamletEnv,
    ) -> nn.Module:
        """Build network from brain_config (DRY helper for q_network and target_network).

        Args:
            brain_config: Brain configuration specifying the three slots
            obs_dim: Observation dimension
            action_dim: Action dimension
            env: Environment carrying the compiled token schema

        Returns:
            Constructed network module (not yet moved to device)

        """
        return NetworkFactory.build(brain_config, obs_dim=obs_dim, action_dim=action_dim, token_spec=env.token_spec)

    def _store_episode_and_reset(self, agent_idx: int) -> bool:
        """Store accumulated episode for agent and reset buffers."""
        if not self.is_recurrent or not self.current_episodes:
            return False

        episode = self.current_episodes[agent_idx]
        if len(episode["observations"]) == 0:
            return False

        self._bind_training()
        sequential_buffer = cast(SequentialReplayBuffer, self.replay_buffer)

        # Evict each payment and its evidence together, even under tail retention.
        episode_data = {
            "observations": torch.stack(episode["observations"]),
            "actions": torch.stack(episode["actions"]),
            "rewards": torch.stack(episode["rewards"]),
            "reward_evidence": torch.stack(episode["reward_evidence"]),
            "dones": torch.stack(episode["dones"]),
            "next_observations": torch.stack(episode["next_observations"]),
        }

        sequential_buffer.store_captured_episode(
            episode_data,
            next_action_masks=torch.stack(episode["next_action_masks"]),
            legality_recorded=torch.stack(episode["legality_recorded"]),
            collected_stage=self._practice_stage,
        )

        self.current_episodes[agent_idx] = self._new_episode_container()
        return True

    def _reset_hidden_state(self, agent_idx: int) -> None:
        """Zero the population-owned rollout memory for a single agent (episode boundary)."""
        if not self.is_recurrent:
            return

        assert self.rollout_hidden is not None, "rollout_hidden is seeded in __init__ for recurrent populations"
        h, c = self.rollout_hidden
        hidden = self._episode_telemetry.hidden
        norm = torch.linalg.vector_norm(h[:, agent_idx, :]).double()
        self._episode_telemetry = replace(
            self._episode_telemetry,
            hidden=HiddenResetTelemetry(resets=hidden.resets + 1, norm_sum=norm if hidden.norm_sum is None else hidden.norm_sum + norm),
        )
        # In-place zeroing is deliberate and safe: every producer of rollout_hidden
        # runs under torch.no_grad(), so there is no autograd graph to corrupt.
        # Do not "fix" this into a clone.
        h[:, agent_idx, :] = 0.0
        c[:, agent_idx, :] = 0.0

    @torch.no_grad()
    def _rollout_q(self, eligible: torch.Tensor) -> torch.Tensor:
        if self.is_recurrent:
            recurrent = cast(QNetwork, self.q_network)
            assert self.rollout_hidden is not None
            h, c = self.rollout_hidden
            sequence, (next_h, next_c) = recurrent(self.current_obs.unsqueeze(1), (h, c))
            # Preserve the full forward shape for reproducible scores. A fixed-size
            # mask also avoids gathering and scattering variable-length rows on CUDA.
            live = eligible[None, :, None]
            self.rollout_hidden = torch.where(live, next_h, h), torch.where(live, next_c, c)
            values = sequence[:, 0]
        else:
            values = self.q_network(self.current_obs)
        self.last_selected_q_values = values
        return cast(torch.Tensor, values)

    def _validate_selection(self, env: VectorizedHamletEnv, masks: torch.Tensor, eligible: torch.Tensor) -> None:
        if eligible.dtype != torch.bool or eligible.shape != (self.num_agents,) or eligible.device != self.current_obs.device:
            raise ValueError("Action eligibility must be bool[N] on the Q device")
        if masks.dtype != torch.bool or masks.shape != (self.num_agents, self.action_dim) or masks.device != eligible.device:
            raise ValueError("Action masks must be bool[N,A] on the Q device")
        empty = eligible & ~masks.any(dim=1)
        if bool(empty.any()):
            raise exhausted_mask(env, masks, empty, phase="selection", message="eligible rows have no legal actions")

    def _select_eligible(
        self,
        values: torch.Tensor,
        state: BatchedAgentState,
        masks: torch.Tensor,
        eligible: torch.Tensor,
    ) -> torch.Tensor:
        actions = values.argmax(dim=1)
        if bool(eligible.any()):
            # Every world's noise is drawn at full width from its own identity and its own
            # decision index (S1): which other lanes are live cannot move a row's draw.
            draws = world_selection_draws(context=self.env.vfs_randomness.context, decision_indices=state.survival_times)
            view = BatchedAgentState(
                observations=state.observations[eligible],
                actions=state.actions[eligible],
                rewards=state.rewards[eligible],
                dones=~eligible[eligible],
                epsilons=state.epsilons[eligible],
                intrinsic_rewards=state.intrinsic_rewards[eligible],
                survival_times=state.survival_times[eligible],
                device=state.device,
            )
            selected = self.exploration.select_actions(values[eligible], view, masks[eligible], draws=draws[eligible])
            if selected.shape != actions[eligible].shape or selected.dtype != torch.int64 or selected.device != actions.device:
                raise ValueError("Provider actions must be int64[eligible rows] on the Q device")
            actions[eligible] = selected
        return actions

    # ------------------------------------------------------------------ #
    # Telemetry synchronisation helpers
    # ------------------------------------------------------------------ #
    def _get_current_epsilon_value(self) -> float:
        """Read the current runtime's independent global selector."""
        return self.exploration.epsilon

    def _sync_curriculum_metrics(self) -> None:
        """Publish the practice stage every world plays at reset and step."""
        for idx in range(self.num_agents):
            self.runtime_registry.set_curriculum_stage(agent_idx=idx, stage=self.env.practice_stage)

    def sync_exploration_metrics(self) -> None:
        """
        Synchronise exploration parameters (epsilon, intrinsic weight) to registry.

        Also refreshes current_epsilons to keep action selection in sync with telemetry.
        """
        self._require_operation_idle()
        if self._failed_step or self._pending_batch_commit is not None or self._vector_steps or self._owned_reset_pending:
            raise RuntimeError("Reentrant population telemetry publication")
        self._publish_exploration_metrics()

    def _publish_exploration_metrics(self) -> None:
        epsilon_tensor = torch.full(
            (self.num_agents,),
            self._get_current_epsilon_value(),
            dtype=torch.float32,
            device=self.device,
        )
        self.current_epsilons = epsilon_tensor

        for idx in range(self.num_agents):
            self.runtime_registry.set_epsilon(agent_idx=idx, epsilon=epsilon_tensor[idx])

    def episode_reward_prefix(self, *, lane: int, steps: int) -> RewardRow:
        """Read exactly the eligible prefix acknowledged by the episode consumer."""
        if not 0 <= steps <= int(self.episode_step_counts[lane]):
            raise ValueError("Episode reward prefix exceeds available eligible rows")
        return self._accumulate_episode_rewards(lane, steps)

    def _accumulate_episode_rewards(self, lane: int, steps: int) -> RewardRow:
        rows = self._episode_reward_rows
        assert rows is not None
        return accumulate_rows(rows[:steps, lane].tolist())

    def _finalize_episode(self, agent_idx: int, reason: CompletionReason) -> EpisodeCompletion | None:
        """Close one nonempty lane once and retain its final owned readings."""
        if bool(self.episode_completed[agent_idx]):
            return None
        survival_time = int(self.episode_step_counts[agent_idx].item())
        if survival_time == 0:
            return None
        if self.is_recurrent and not self._store_episode_and_reset(agent_idx):
            raise RuntimeError("A nonempty episode lost its recurrent transitions.")
        terminal = None
        if reason == "authored_terminal":
            terminal = self.env.terminal_for_lane(agent_idx)
        completion = EpisodeCompletion(
            agent_idx=agent_idx,
            reason=reason,
            survival_time=survival_time,
            final_observation=self.current_obs[agent_idx].detach().cpu().clone(),
            final_state=self.env.vfs_registry.agent_state()[agent_idx].detach().cpu().clone(),
            terminal=terminal,
        )
        envelope = None
        if self._owned_episode is not None:
            if not bool(self._episode_entropy_present[agent_idx]):
                raise RuntimeError("A nonempty owned episode has no eligible policy entropy snapshot")
            batch, horizon, worlds, sequences = self._owned_episode
            total, extrinsic, intrinsic, shaping, adjustment = self._accumulate_episode_rewards(agent_idx, survival_time)
            ending = WorldEnding(worlds[agent_idx], reason, terminal, survival_time)
            name, direction, score = lane_progress(self.env.level, self.env, agent_idx, ending)
            envelope = LaneOutcome(
                outcome=completion,
                batch_episode=batch,
                planned_horizon=horizon,
                reward_total=total,
                reward_extrinsic=extrinsic,
                reward_intrinsic=intrinsic,
                reward_shaping=shaping,
                reward_adjustment=adjustment,
                reward_composition=derive_composition(total, extrinsic, intrinsic, shaping, adjustment),
                policy_entropy=float(self._episode_entropies[agent_idx].item()),
                progress_measure=name,
                progress_better=direction,
                progress_value=score,
                world_id=worlds[agent_idx],
                world_episode_seq=sequences[agent_idx],
            )
        self.episode_completed[agent_idx] = True
        self.episode_completions[agent_idx] = completion
        if envelope is not None:
            # Pin authoritative content at publication, before any public read.
            # Fingerprints survive accepted resets so delayed/partial commits
            # retain authority without retaining every episode's tensor payloads.
            identity = envelope.batch_episode, envelope.outcome.agent_idx
            self._published_outcome_fingerprints[identity] = self._outcome_fingerprint(envelope)
            self._published_events[identity] = replace(envelope)
            self._completed_outcomes = (*self._completed_outcomes, envelope)
        self.runtime_registry.record_survival_time(agent_idx=agent_idx, steps=survival_time)
        self._publish_exploration_metrics()
        self._reset_hidden_state(agent_idx)
        self._retain_participant_roster()
        return completion

    def flush_episode(self, agent_idx: int, reason: RunnerCompletionReason) -> EpisodeCompletion | None:
        """Complete a surviving lane for an explicit external stop without changing replay done."""
        if type(reason) is not str or reason not in get_args(RunnerCompletionReason):
            raise ValueError(f"Unknown runner completion reason {reason!r}")
        self._require_operation_idle()
        if self._preparing_checkpoint is not None or self._step_active or self._failed_step or self._pending_batch_commit is not None:
            raise RuntimeError("Cannot flush during running, restoring or failed population work")
        if self._vector_steps or self._owned_reset_pending:
            raise RuntimeError("Complete pending population work before flushing")
        self._step_active = True
        try:
            prior = self._validate_owned_training()
            completed = prior.completed.clone()
            if int(prior.counts[agent_idx]) > 0:
                completed[agent_idx] = True
            candidate = replace(prior, completed=completed)
            self._checkpoint_revision += 1
            try:
                result = self._finalize_episode(agent_idx, reason)
                assert self._initial_decision is not None
                self.env.validate_initial_participation(
                    accepted=prior.accepted, participation=self._initial_decision.participation, predecessor=prior.observation
                )
                if not self._parent_reading_matches(candidate):
                    raise ValueError("Flush callback changed the owned population reading")
                self._prior_reading = candidate
                self._check_owned_state()
                return result
            except Exception as error:
                self._quarantine_participation(error)
                raise
        finally:
            self._step_active = False

    def select_greedy_actions(self, env: VectorizedHamletEnv) -> torch.Tensor:
        """
        Select greedy actions with action masking for inference.

        This is the canonical way to select actions during inference.
        Uses the same action masking logic as training to prevent boundary violations.

        Args:
            env: Environment to get action masks from

        Returns:
            actions: [num_agents] tensor of selected actions
        """
        frame = self._begin_selection()
        try:
            with torch.no_grad():
                eligible = ~env.dones & ~self.episode_completed
                action_masks = env.get_action_masks()
                self._revalidate_selection(frame)
                self._validate_selection(env, action_masks, eligible)
                q_values = self._rollout_q(eligible)
                actions = q_values.argmax(dim=1)
                actions[eligible] = q_values[eligible].masked_fill(~action_masks[eligible], -torch.inf).argmax(dim=1)
                return actions
        except Exception as error:
            self._check_selection_exception(frame, error)
            raise
        finally:
            if self._selection_frame is frame:
                self._selection_frame = None

    def select_epsilon_greedy_actions(self, env: VectorizedHamletEnv, epsilon: float) -> torch.Tensor:
        """
        Select epsilon-greedy actions with action masking.

        With probability epsilon, select random valid action.
        With probability (1-epsilon), select greedy action.

        Args:
            env: Environment to get action masks from
            epsilon: Exploration rate [0, 1]

        Returns:
            actions: [num_agents] tensor of selected actions
        """
        frame = self._begin_selection()
        try:
            with torch.no_grad():
                eligible = ~env.dones & ~self.episode_completed
                action_masks = env.get_action_masks()
                self._revalidate_selection(frame)
                self._validate_selection(env, action_masks, eligible)
                q_values = self._rollout_q(eligible)
                epsilons = torch.full((self.num_agents,), epsilon, device=self.device, dtype=torch.float32)
                return epsilon_greedy_action_selection_eligible(
                    q_values=q_values,
                    epsilons=epsilons,
                    action_masks=action_masks,
                    eligible=eligible,
                    # The same per-world draws training would take at this decision of this world episode.
                    draws=world_selection_draws(context=env.vfs_randomness.context, decision_indices=env.step_counts),
                )
        except Exception as error:
            self._check_selection_exception(frame, error)
            raise
        finally:
            if self._selection_frame is frame:
                self._selection_frame = None

    def step_population(self, envs: VectorizedHamletEnv) -> BatchedAgentState:
        """Execute once; retain truthful progress and quarantine irreversible failures."""
        self._require_operation_idle()
        if self._step_active or self._failed_step or self._preparing_checkpoint is not None or self._pending_batch_commit is not None:
            raise RuntimeError("Reentrant or quarantined population step")
        if envs is not self.env or self._accepted is None or self._clock_ledger_restore_unavailable:
            raise ValueError("Step requires this population's bound current ENV and complete clocks")
        if self._vector_steps:
            raise RuntimeError("Resolve the pending vector step before another population step")
        if not self._practice_installed or envs.practice_stage != self._practice_stage:
            raise RuntimeError(
                "The learner has no practice stage, or not the one its worlds play. Call restore_practice() before the first episode "
                "of a launch and give prepare_episode() the learner's stage"
            )
        self._step_active = True
        try:
            self._validate_owned_training()
            state = self._execute_population_step(envs)
            record = next(iter(self._vector_steps.values()))
            self._vector_step_progress = dict(
                vector_tick=record.vector_tick,
                status="completed",
                last_reached_stage="completed",
                accepted_identity=self._accepted_identity(record.accepted),
            )
            self._vector_stage = "completed"
            self._vector_steps = {}
            return state
        except Exception as error:
            if self._vector_steps:
                record = next(iter(self._vector_steps.values()))
                self._vector_step_progress = dict(
                    vector_tick=record.vector_tick,
                    status="failed",
                    last_reached_stage=self._vector_stage,
                    accepted_identity=self._accepted_identity(record.accepted),
                )
                self._failed_step = True
                if self._vector_stage != "prepared":
                    for quarantine in (
                        lambda: self.exploration.quarantine_episode(accepted=record.accepted, reason="runtime_failure"),
                        lambda: self.env.abandon_episode(accepted=record.accepted, reason="runtime_failure"),
                    ):
                        try:
                            quarantine()
                        except Exception as quarantine_error:
                            error.add_note(f"Quarantine failure retained with original step error: {quarantine_error!r}")
            raise
        finally:
            self._step_active = False

    def _execute_population_step(
        self,
        envs: VectorizedHamletEnv,
    ) -> BatchedAgentState:
        """
        Execute one training step for entire population.

        Args:
            envs: Vectorized environment (same as self.env)

        Returns:
            BatchedAgentState with all agent data after step
        """

        # POP-004: Validate device consistency to prevent cryptic PyTorch errors
        # Compare device types robustly - cuda:0 == cuda (default device)
        def _same_device(a: torch.device, b: torch.device) -> bool:
            """Check if two devices are the same, handling cuda vs cuda:0."""
            if a.type != b.type:
                return False
            if a.type == "cuda":
                # cuda (no index) means device 0, same as cuda:0
                a_idx = a.index if a.index is not None else 0
                b_idx = b.index if b.index is not None else 0
                return a_idx == b_idx
            return True

        if not _same_device(self.current_obs.device, self.device):
            raise RuntimeError(
                f"Observation tensor on {self.current_obs.device} but population on {self.device}. "
                f"Ensure environment and population use the same device."
            )

        if bool(self.episode_completed.all()):
            raise RuntimeError("Population episode is complete; call reset before stepping.")
        if self._owned_reset_pending:
            raise RuntimeError("Reset the explicitly begun batch before stepping")
        prior = self._validate_owned_training()
        active_on_entry = ~envs.dones.clone()
        if bool((active_on_entry & self.episode_completed).any()):
            raise RuntimeError("A completed population lane cannot enter another transition.")
        self._bind_training()
        self._validate_owned_training()
        self._checkpoint_revision += 1
        action_masks = envs.get_action_masks()
        self._validate_owned_training()
        self._validate_selection(envs, action_masks, active_on_entry)
        q_values = self._rollout_q(active_on_entry)
        self._validate_owned_training()

        if self._owned_episode is not None:
            if not bool(torch.isfinite(q_values[active_on_entry]).all()):
                raise ValueError("Owned policy Q-values must be finite at the eligible predecessor")
            if q_values.shape[-1] == 1:
                # A finite deterministic vocabulary has zero entropy. Validate
                # Q first: this is not a fallback for NaN or infinite inputs.
                entropy = torch.zeros_like(q_values[:, 0])
            else:
                probabilities = torch.softmax(q_values, dim=-1)
                entropy = -(probabilities * torch.log(probabilities + 1e-10)).sum(dim=-1) / torch.log(
                    torch.tensor(q_values.shape[-1], dtype=torch.float32, device=q_values.device)
                )
            if not bool(torch.isfinite(entropy[active_on_entry]).all()):
                raise ValueError("Owned policy entropy must be finite at the eligible predecessor")
            active_cpu = active_on_entry.detach().cpu()
            self._episode_entropies[active_cpu] = entropy[active_on_entry].detach().cpu().double()
            self._episode_entropy_present[active_cpu] = True

        self._validate_owned_training()
        self._sync_curriculum_metrics()
        self._validate_owned_training()

        temp_state = BatchedAgentState(
            observations=self.current_obs,
            actions=torch.zeros(self.num_agents, dtype=torch.long, device=self.device),
            rewards=torch.zeros(self.num_agents, device=self.device),
            dones=torch.zeros(self.num_agents, dtype=torch.bool, device=self.device),
            epsilons=self.current_epsilons,
            intrinsic_rewards=torch.zeros(self.num_agents, device=self.device),
            survival_times=envs.step_counts.clone(),
            device=self.device,
        )
        actions = self._select_eligible(q_values, temp_state, action_masks, active_on_entry)

        # Environment rewards already include the DAC terms and the authored composition.
        prepared = self._prepare_vector_step(
            accepted=self._accepted,
            world_ids=self._accepted.world_ids,
            predecessor=self.current_obs,
            actions=actions,
            active_on_entry=active_on_entry,
        )
        next_obs, rewards, dones, info = envs.step(actions, vector_step=prepared)

        info["entry_action_masks"] = action_masks
        active_on_entry = info["active_on_entry"]
        newly_terminal = info["newly_terminal"]
        components = info["reward_components"]
        if self._owned_episode is not None:
            # Lanes start together or are retired at reset, and never reactivate.
            # Thus the eligible rows of every lane form a contiguous prefix.
            assert self._episode_reward_rows is not None
            self._episode_reward_rows[envs.global_tick - 1].copy_(
                torch.stack(
                    (rewards, components["extrinsic"], components["intrinsic"], components["shaping"], components["adjustment"]), dim=1
                )
            )

        handoff = info["intrinsic_transition"]
        if not isinstance(handoff, IntrinsicStepHandoff) or handoff.accepted is not self._accepted:
            raise ValueError("ENV returned a foreign intrinsic handoff")
        record = self._vector_steps[prepared]
        context = handoff.context
        if next_obs.shape != record.predecessor.shape or next_obs.dtype != torch.float32 or next_obs.device != self.device:
            raise ValueError("ENV successor disagrees with the selected parent observation geometry")
        if self._vector_stage != "executing" or context.vector_tick != record.vector_tick or handoff.stamp.world_ids != record.world_ids:
            raise ValueError("ENV did not claim this exact vector step")
        if any(
            not torch.equal(a, b)
            for a, b in (
                (context.predecessor, record.predecessor),
                (context.actions, record.actions),
                (context.active_on_entry, record.active_on_entry),
                (context.successor, next_obs),
                (active_on_entry, record.active_on_entry),
                (handoff.stamp.eligible, record.active_on_entry),
            )
        ):
            raise ValueError("ENV handoff changed the owned canonical transition")
        self._vector_stage = "env_returned"
        next_counts = prior.counts + active_on_entry.long()
        if (
            not self._same_reading(info["step_counts"], next_counts)
            or not self._same_reading(envs.step_counts, next_counts)
            or not bool(torch.isfinite(next_obs).all())
            or info["successor_action_masks"].shape != (self.num_agents, self.action_dim)
            or info["successor_action_masks"].dtype != torch.bool
            or info["successor_action_masks"].device != self.device
        ):
            raise ValueError("ENV return disagrees with the owned next population cut")
        successor = _PopulationReading(
            self._accepted,
            record.vector_tick,
            next_obs.detach().clone(),
            dones.detach().clone(),
            next_counts.detach().clone(),
            prior.completed | newly_terminal,
            next_counts.detach().clone(),
            info["successor_action_masks"].detach().clone(),
        )
        self._returned_step = copy.deepcopy(
            dict(
                observations=next_obs,
                rewards=rewards,
                dones=dones,
                components=components,
                successor_action_masks=info["successor_action_masks"],
            )
        )
        intrinsic_rewards = components["provider_intrinsic_raw"].detach().clone()
        for row, scale in enumerate(components["runtime_intrinsic_scale"]):
            self.runtime_registry.set_intrinsic_weight(agent_idx=row, weight=scale)

        evidence = self._reward_layout.pack(info, rewards)
        if self.is_recurrent:
            evidence = evidence.cpu()
            for agent_idx in torch.nonzero(active_on_entry, as_tuple=False).flatten().tolist():
                episode = self.current_episodes[agent_idx]
                episode["observations"].append(self.current_obs[agent_idx].detach().cpu().clone())
                episode["actions"].append(actions[agent_idx].detach().cpu().clone())
                episode["rewards"].append(rewards[agent_idx].detach().cpu().clone())
                episode["reward_evidence"].append(evidence[agent_idx].clone())
                episode["dones"].append(dones[agent_idx].detach().cpu().clone())
                episode["next_observations"].append(next_obs[agent_idx].detach().cpu().clone())
                episode["next_action_masks"].append(info["successor_action_masks"][agent_idx].detach().cpu().clone())
                episode["legality_recorded"].append(torch.tensor(True, dtype=torch.bool))
        else:
            rows = torch.nonzero(active_on_entry, as_tuple=False).flatten()
            flat_buffer = cast(ReplayBuffer | PrioritizedReplayBuffer, self.replay_buffer)
            flat_buffer.push_recorded(
                observations=self.current_obs[rows],
                actions=actions[rows],
                rewards=rewards[rows],
                reward_evidence=evidence[rows],
                next_observations=next_obs[rows],
                dones=dones[rows],
                next_action_masks=info["successor_action_masks"][rows],
                collected_stage=self._practice_stage,
            )

        self._vector_stage = "replay_admitted"
        receipts = self.exploration.admit_and_service(context=context, stamp=handoff.stamp, accepted=handoff.accepted)
        replacement = self._clock_ledger.advance(
            predictor_admitted_rows=sum(receipt.admitted_rows for receipt in receipts),
            predictor_consumed_minibatches=sum(receipt.optimizer_updates for receipt in receipts),
            predictor_dropped_rows=sum(receipt.dropped_rows for receipt in receipts),
        )
        self._service_receipts = receipts
        self._clock_ledger = replacement
        loss_sum, loss_updates, inverse_sum, forward_sum, split_updates = self.exploration.last_service_losses()
        curiosity = self._episode_telemetry.curiosity
        updates = sum(receipt.optimizer_updates for receipt in receipts)
        self._episode_telemetry = replace(
            self._episode_telemetry,
            curiosity=CuriosityTelemetry(
                optimizer_updates=curiosity.optimizer_updates + updates,
                overflow_updates=curiosity.overflow_updates + sum(receipt.mandatory_service_updates for receipt in receipts),
                loss_sum=curiosity.loss_sum + loss_sum,
                loss_updates=curiosity.loss_updates + loss_updates,
                inverse_loss_sum=curiosity.inverse_loss_sum + inverse_sum,
                forward_loss_sum=curiosity.forward_loss_sum + forward_sum,
                split_updates=curiosity.split_updates + split_updates,
                readings=MappingProxyType(dict(self.exploration.reward_readings())),
            ),
        )
        self._vector_stage = "serviced"
        # Preserve the existing advancement cut; allocate/validate before either publication.
        replacement = self._clock_ledger.advance(vector_ticks=1, eligible_transitions=int(active_on_entry.sum().item()))
        self.total_steps = record.vector_tick
        self._clock_ledger = replacement
        self._vector_stage = "advanced"
        self._pace_replay()
        if self.total_steps % self.learner_config.update.train_frequency == 0:
            self._learn()

        # 10. Update current state
        if not self._parent_reading_matches(prior) or self._prior_reading is not prior:
            raise ValueError("A child callback changed the population predecessor")
        assert self._initial_decision is not None
        envs.validate_initial_participation(
            accepted=self._accepted, participation=self._initial_decision.participation, predecessor=successor.observation
        )
        self.current_obs = next_obs

        self.episode_step_counts += active_on_entry.long()
        new_completions = []
        for agent_idx in torch.nonzero(newly_terminal, as_tuple=False).flatten().tolist():
            completion = self._finalize_episode(agent_idx, "authored_terminal")
            if completion is not None:
                new_completions.append(completion)
        info["episode_completions"] = tuple(new_completions)
        envs.validate_initial_participation(
            accepted=self._accepted, participation=self._initial_decision.participation, predecessor=successor.observation
        )
        if not self._parent_reading_matches(successor):
            raise ValueError("Population finalization changed the actual successor reading")
        self._prior_reading = successor

        # 12. Construct BatchedAgentState
        # Note: rewards from environment already contain full DAC composition including intrinsic.
        # We do NOT add intrinsic_rewards again to avoid double-counting.
        # intrinsic_rewards is kept for logging/tracking purposes only.
        total_rewards = rewards

        # 10. Construct and return batched agent state
        # Add Q-values to info for recording (clone to CPU to avoid GPU memory issues)
        info["q_values"] = [q_values[i].cpu().tolist() for i in range(self.num_agents)]

        state = BatchedAgentState(
            observations=next_obs,
            actions=actions,
            rewards=total_rewards,
            dones=dones,
            epsilons=self.current_epsilons,
            intrinsic_rewards=intrinsic_rewards,
            survival_times=info["step_counts"],
            device=self.device,
            info=info,  # Pass environment info (includes successful_interactions, q_values)
        )

        return state

    def build_telemetry_snapshot(self, episode_index: int | None = None) -> dict:
        """
        Construct JSON-safe telemetry snapshot for all agents.

        Args:
            episode_index: Optional episode index to include in payload.

        Returns:
            Dict with schema version, episode index, and per-agent telemetry.
        """
        agents = [self.runtime_registry.get_snapshot_for_agent(i).to_dict() for i in range(self.num_agents)]
        payload = {
            "schema_version": TELEMETRY_SCHEMA_VERSION,
            "episode_index": int(episode_index) if episode_index is not None else None,
            "agents": agents,
        }
        return payload

    def update_curriculum_tracker(self, rewards: torch.Tensor, dones: torch.Tensor) -> None:
        """Update curriculum tracker with episode rewards/dones."""
        self._require_operation_idle()
        if self._failed_step or self._owned_reset_pending or self._vector_steps or self._pending_batch_commit is not None:
            raise RuntimeError("Pending population work cannot update curriculum telemetry")
        if hasattr(self.curriculum, "tracker") and self.curriculum.tracker is not None:
            self.curriculum.tracker.update_step(rewards, dones)

    def get_training_metrics(self) -> dict:
        """Get recent training metrics for logging.

        Returns:
            Dictionary with TD error, loss, Q-values mean, and training step.
            Returns None values if no training has occurred yet.
        """
        return {
            "td_error": self.last_td_error,
            "training_step": self.last_training_step,
        }

    def get_checkpoint_state(self) -> dict:
        """
        Get complete checkpoint state for saving (P1.1 complete checkpointing).

        Returns comprehensive state dict including:
        - Version number
        - Q-network weights
        - Target network weights
        - Optimizer state
        - Target reward policy and any running scale
        - Scheduler state or explicit null when no scheduler is configured
        - Training counters
        - Replay buffer contents
        - Exploration strategy state
        - Exact universe metadata for identity validation

        Returns:
            Complete checkpoint state dictionary
        """
        return self._checkpoint_state(defer_rows=False)

    def _checkpoint_state(self, *, defer_rows: bool) -> dict[str, Any]:
        self._require_operation_idle()
        if self._owned_reset_pending:
            raise RuntimeError("An outstanding owned reset cannot export a checkpoint")
        failed_diagnostic = self._failed_step and self._has_failed_step_diagnostic()
        if self._failed_step and not failed_diagnostic:
            raise RuntimeError("Failed reset or unclassified work cannot export a healthy checkpoint")
        if self._step_active or self._pending_batch_commit is not None or (self._vector_steps and not self._failed_step):
            raise RuntimeError("In-progress vector work cannot masquerade as a healthy checkpoint")
        replay: dict[str, Any] | CapturedRows
        if defer_rows and isinstance(self.replay_buffer, ReplayBuffer):
            replay = self.replay_buffer.capture_rows(expected_obs_dim=self.env.observation_dim)
        else:
            replay = self.replay_buffer.serialize()
        state = {
            "version": POPULATION_CHECKPOINT_FORMAT_VERSION,
            "clock_ledger": asdict(self.clock_ledger),
            "vector_step_progress": self.vector_step_progress,
            "q_network": self.q_network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "optimizer_parameter_updates": list(self._optimizer_parameter_updates),
            "optimizer_update_origin": copy.copy(self._optimizer_update_origin),
            "reward_transform": {
                "policy": self._learner.reward_transform.model_dump(),
                "scale": asdict(self._learner.reward_scale) if self._learner.reward_scale is not None else None,
            },
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "total_steps": self.total_steps,
            "exploration_state": self._checkpoint_exploration_state(failed_diagnostic=failed_diagnostic),
            "universe_metadata": {
                "agent_state_names": list(self.env.vfs_registry.agent_state_names),
                "obs_dim": self.env.observation_dim,
                "observation_schema_hash": self.env.level.observation_schema_hash,
                "action_dim": self.action_dim,
            },
            "target_network": self.target_network.state_dict(),
            "training_step_counter": self.training_step_counter,
            "replay_buffer": replay,
        }
        return state

    def _checkpoint_exploration_state(self, *, failed_diagnostic: bool) -> dict[str, Any]:
        if failed_diagnostic:
            return cast(dict[str, Any], self.exploration.diagnostic_state())
        return cast(dict[str, Any], self.exploration.checkpoint_state())

    def _has_failed_step_diagnostic(self) -> bool:
        progress = self._vector_step_progress
        if not self._failed_step or not self._vector_steps or progress is None:
            return False
        record = next(iter(self._vector_steps.values()))
        if (
            progress["status"] == "failed"
            and progress["last_reached_stage"] == self._vector_stage
            and progress["vector_tick"] == record.vector_tick
            and progress["accepted_identity"] == self._accepted_identity(record.accepted)
        ):
            return True
        return False

    @staticmethod
    def _require_exact_mapping(label: str, incoming_state: object, expected_keys: frozenset[str]) -> Mapping[str, object]:
        if not isinstance(incoming_state, Mapping):
            raise ValueError(f"Population checkpoint {label} must be a mapping; got {type(incoming_state).__name__}.")
        incoming_keys = set(incoming_state)
        if incoming_keys != expected_keys:
            missing = sorted(expected_keys - incoming_keys)
            unknown = sorted(incoming_keys - expected_keys)
            raise ValueError(f"Population checkpoint {label} key mismatch: missing={missing}, unknown={unknown}.")
        return incoming_state

    @staticmethod
    def _require_nonnegative_int(label: str, value: object) -> int:
        if type(value) is not int or value < 0:
            raise ValueError(f"Population checkpoint {label} mismatch: expected a non-negative integer, got {value!r}.")
        return value

    @staticmethod
    def _require_finite_real(label: str, value: object) -> float:
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
            raise ValueError(f"Population checkpoint {label} must be a finite real number; got {value!r}.")
        return float(value)

    @staticmethod
    def _validate_network_checkpoint_state(
        state_key: str,
        incoming_state: object,
        current_state: Mapping[str, torch.Tensor],
    ) -> None:
        if not isinstance(incoming_state, Mapping):
            raise ValueError(f"Population checkpoint {state_key} must be a parameter mapping.")

        incoming_keys = set(incoming_state)
        current_keys = set(current_state)
        if incoming_keys != current_keys:
            missing = sorted(current_keys - incoming_keys)
            unknown = sorted(incoming_keys - current_keys)
            raise ValueError(f"Population checkpoint {state_key} key mismatch: missing={missing}, unknown={unknown}.")

        for parameter_name, current_tensor in current_state.items():
            incoming_tensor = incoming_state[parameter_name]
            if not isinstance(incoming_tensor, torch.Tensor):
                raise ValueError(
                    f"Population checkpoint {state_key}.{parameter_name} must be a tensor; " f"got {type(incoming_tensor).__name__}."
                )
            if incoming_tensor.shape != current_tensor.shape:
                raise ValueError(
                    f"Population checkpoint {state_key} shape mismatch for {parameter_name}: "
                    f"checkpoint={tuple(incoming_tensor.shape)}, current={tuple(current_tensor.shape)}."
                )
            if incoming_tensor.dtype != current_tensor.dtype:
                raise ValueError(
                    f"Population checkpoint {state_key} dtype mismatch for {parameter_name}: "
                    f"checkpoint={incoming_tensor.dtype}, current={current_tensor.dtype}."
                )
            if (incoming_tensor.is_floating_point() or incoming_tensor.is_complex()) and not torch.isfinite(incoming_tensor).all():
                raise ValueError(f"Population checkpoint {state_key}.{parameter_name} contains non-finite values.")

    @classmethod
    def _validate_optimizer_checkpoint_state(
        cls,
        label: str,
        incoming_state: object,
        optimizer: torch.optim.Optimizer,
        *,
        allow_learning_rate_change: bool = False,
    ) -> tuple[float, ...]:
        state = cls._require_exact_mapping(label, incoming_state, frozenset({"state", "param_groups"}))
        saved_state = state["state"]
        saved_groups = state["param_groups"]
        if not isinstance(saved_state, Mapping):
            raise ValueError(f"Population checkpoint {label}.state must be a mapping.")
        if not isinstance(saved_groups, list):
            raise ValueError(f"Population checkpoint {label}.param_groups must be a list.")
        if len(saved_groups) != len(optimizer.param_groups):
            raise ValueError(
                f"Population checkpoint {label} parameter-group count mismatch: "
                f"checkpoint={len(saved_groups)}, current={len(optimizer.param_groups)}."
            )

        current_serialized_groups = optimizer.state_dict()["param_groups"]
        parameter_by_saved_id: dict[int, torch.Tensor] = {}
        expected_state_keys_by_saved_id: dict[int, frozenset[str]] = {}
        saved_learning_rates: list[float] = []
        for group_index, (saved_group, current_group, current_serialized_group) in enumerate(
            zip(saved_groups, optimizer.param_groups, current_serialized_groups, strict=True)
        ):
            if not isinstance(saved_group, Mapping):
                raise ValueError(f"Population checkpoint {label}.param_groups[{group_index}] must be a mapping.")
            expected_group_keys = set(current_serialized_group)
            saved_group_keys = set(saved_group)
            if saved_group_keys != expected_group_keys:
                missing = sorted(expected_group_keys - saved_group_keys)
                unknown = sorted(saved_group_keys - expected_group_keys)
                raise ValueError(
                    f"Population checkpoint {label}.param_groups[{group_index}] key mismatch: " f"missing={missing}, unknown={unknown}."
                )
            group_label = f"{label}.param_groups[{group_index}]"
            for group_key, current_value in current_serialized_group.items():
                if group_key == "params":
                    continue
                saved_value = saved_group[group_key]
                value_label = f"{group_label}.{group_key}"
                if group_key == "lr":
                    if type(saved_value) is not type(current_value):
                        raise ValueError(
                            f"Population checkpoint {value_label} type mismatch: "
                            f"checkpoint={type(saved_value).__name__}, current={type(current_value).__name__}."
                        )
                    learning_rate = cls._require_finite_real(value_label, saved_value)
                    if learning_rate < 0.0:
                        raise ValueError(f"Population checkpoint {value_label} must be non-negative; got {learning_rate}.")
                    if not allow_learning_rate_change and learning_rate != float(current_value):
                        raise ValueError(
                            f"Population checkpoint {value_label} mismatch: checkpoint={learning_rate}, current={current_value}."
                        )
                    saved_learning_rates.append(learning_rate)
                    continue
                cls._validate_exact_checkpoint_value(value_label, saved_value, current_value)

            saved_parameter_ids = saved_group["params"]
            current_parameters = current_group["params"]
            if not isinstance(saved_parameter_ids, list):
                raise ValueError(f"Population checkpoint {label}.param_groups[{group_index}].params must be a list.")
            if len(saved_parameter_ids) != len(current_parameters):
                raise ValueError(
                    f"Population checkpoint {label} parameter count mismatch in group {group_index}: "
                    f"checkpoint={len(saved_parameter_ids)}, current={len(current_parameters)}."
                )
            for parameter_index, (saved_id, parameter) in enumerate(zip(saved_parameter_ids, current_parameters, strict=True)):
                if isinstance(saved_id, bool) or not isinstance(saved_id, int):
                    raise ValueError(
                        f"Population checkpoint {label}.param_groups[{group_index}].params[{parameter_index}] "
                        "must be an integer parameter id."
                    )
                if saved_id in parameter_by_saved_id:
                    raise ValueError(f"Population checkpoint {label} repeats parameter id {saved_id}.")
                if not isinstance(parameter, torch.Tensor):
                    raise ValueError(f"Current {label} parameter {parameter_index} in group {group_index} is not a tensor.")
                parameter_by_saved_id[saved_id] = parameter
                expected_state_keys_by_saved_id[saved_id] = cls._optimizer_parameter_state_keys(optimizer, current_group)

        if any(isinstance(saved_id, bool) or not isinstance(saved_id, int) for saved_id in saved_state):
            raise ValueError(f"Population checkpoint {label}.state entries must map integer ids to mappings.")
        unknown_state_ids = set(saved_state) - set(parameter_by_saved_id)
        if unknown_state_ids:
            raise ValueError(f"Population checkpoint {label}.state has unknown parameter ids: {sorted(unknown_state_ids)}.")
        for saved_id, parameter_state in saved_state.items():
            if not isinstance(parameter_state, Mapping):
                raise ValueError(f"Population checkpoint {label}.state entries must map integer ids to mappings.")
            parameter = parameter_by_saved_id[saved_id]
            expected_state_keys = expected_state_keys_by_saved_id[saved_id]
            if set(parameter_state) != expected_state_keys:
                missing = sorted(expected_state_keys - set(parameter_state))
                unknown = sorted(set(parameter_state) - expected_state_keys)
                raise ValueError(f"Population checkpoint {label}.state[{saved_id!r}] key mismatch: missing={missing}, unknown={unknown}.")
            for value_key, value in parameter_state.items():
                value_label = f"{label}.state[{saved_id!r}].{value_key}"
                if not isinstance(value, torch.Tensor):
                    raise ValueError(f"Population checkpoint {value_label} must be a tensor; got {type(value).__name__}.")
                if value_key == "step":
                    if value.shape != torch.Size([]) or value.dtype is not torch.float32:
                        raise ValueError(f"Population checkpoint {value_label} must be a scalar torch.float32 tensor.")
                    step = float(value.item())
                    if not math.isfinite(step) or step < 0.0 or not step.is_integer():
                        raise ValueError(f"Population checkpoint {value_label} must be a finite non-negative integer-valued scalar.")
                    continue
                if value.shape != parameter.shape:
                    raise ValueError(
                        f"Population checkpoint {value_label} shape mismatch: "
                        f"checkpoint={tuple(value.shape)}, parameter={tuple(parameter.shape)}."
                    )
                if value.dtype != parameter.dtype:
                    raise ValueError(
                        f"Population checkpoint {value_label} dtype mismatch: " f"checkpoint={value.dtype}, parameter={parameter.dtype}."
                    )
                if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all():
                    raise ValueError(f"Population checkpoint {value_label} contains non-finite values.")
                if value_key in {"exp_avg_sq", "max_exp_avg_sq", "square_avg"}:
                    if (cls._optimizer_moment_channels(value) < 0).any():
                        raise ValueError(f"Population checkpoint {value_label} contains a negative squared-gradient moment.")
            if "max_exp_avg_sq" in expected_state_keys:
                maximum = cls._optimizer_moment_channels(parameter_state["max_exp_avg_sq"])
                current = cls._optimizer_moment_channels(parameter_state["exp_avg_sq"])
                if (maximum < current.to(device=maximum.device)).any():
                    raise ValueError(f"Population checkpoint {label}.state[{saved_id!r}].max_exp_avg_sq is below exp_avg_sq.")
        return tuple(saved_learning_rates)

    @staticmethod
    def _optimizer_moment_channels(value: torch.Tensor) -> torch.Tensor:
        # Torch updates real and imaginary channels of complex optimizer state independently.
        return torch.view_as_real(value.resolve_conj()) if value.is_complex() else value

    @classmethod
    def _validate_exact_checkpoint_value(cls, label: str, incoming: object, current: object) -> None:
        if isinstance(current, Mapping):
            if not isinstance(incoming, Mapping):
                raise ValueError(f"Population checkpoint {label} must be a mapping.")
            if set(incoming) != set(current):
                missing = sorted(set(current) - set(incoming))
                unknown = sorted(set(incoming) - set(current))
                raise ValueError(f"Population checkpoint {label} key mismatch: missing={missing}, unknown={unknown}.")
            for key, current_value in current.items():
                cls._validate_exact_checkpoint_value(f"{label}.{key}", incoming[key], current_value)
            return
        if isinstance(current, (list, tuple)):
            if type(incoming) is not type(current) or len(incoming) != len(current):
                raise ValueError(f"Population checkpoint {label} sequence shape/type mismatch.")
            for index, (incoming_value, current_value) in enumerate(zip(incoming, current, strict=True)):
                cls._validate_exact_checkpoint_value(f"{label}[{index}]", incoming_value, current_value)
            return
        if isinstance(current, torch.Tensor):
            if not isinstance(incoming, torch.Tensor) or incoming.shape != current.shape or incoming.dtype != current.dtype:
                raise ValueError(f"Population checkpoint {label} tensor shape/dtype mismatch.")
            if (incoming.is_floating_point() or incoming.is_complex()) and not torch.isfinite(incoming).all():
                raise ValueError(f"Population checkpoint {label} contains non-finite values.")
            if not torch.equal(incoming, current):
                raise ValueError(f"Population checkpoint {label} mismatch against the current configuration.")
            return
        if current is None:
            if incoming is not None:
                raise ValueError(f"Population checkpoint {label} must be null.")
            return
        if type(incoming) is not type(current):
            raise ValueError(
                f"Population checkpoint {label} type mismatch: checkpoint={type(incoming).__name__}, current={type(current).__name__}."
            )
        if isinstance(incoming, bool):
            if incoming != current:
                raise ValueError(f"Population checkpoint {label} mismatch: checkpoint={incoming!r}, current={current!r}.")
            return
        if isinstance(incoming, Real):
            cls._require_finite_real(label, incoming)
        if incoming != current:
            raise ValueError(f"Population checkpoint {label} mismatch: checkpoint={incoming!r}, current={current!r}.")

    @staticmethod
    def _optimizer_parameter_state_keys(
        optimizer: torch.optim.Optimizer,
        parameter_group: Mapping[str, Any],
    ) -> frozenset[str]:
        if isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
            keys = {"step", "exp_avg", "exp_avg_sq"}
            if parameter_group["amsgrad"] is True:
                keys.add("max_exp_avg_sq")
            return frozenset(keys)
        if isinstance(optimizer, torch.optim.SGD):
            return frozenset({"momentum_buffer"}) if float(parameter_group["momentum"]) > 0.0 else frozenset()
        if isinstance(optimizer, torch.optim.RMSprop):
            keys = {"step", "square_avg"}
            if float(parameter_group["momentum"]) > 0.0:
                keys.add("momentum_buffer")
            if parameter_group["centered"] is True:
                keys.add("grad_avg")
            return frozenset(keys)
        raise ValueError(f"Population checkpoint optimizer type {type(optimizer).__name__} is unsupported.")

    @classmethod
    def _validate_scheduler_checkpoint_state(
        cls,
        label: str,
        incoming_state: object,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        optimizer_learning_rates: tuple[float, ...],
    ) -> None:
        current_state = scheduler.state_dict()
        state = cls._require_exact_mapping(label, incoming_state, frozenset(current_state))
        mutable_keys = frozenset({"last_epoch", "_step_count", "_is_initial", "_get_lr_called_within_step", "_last_lr"})
        for key, current_value in current_state.items():
            if key not in mutable_keys:
                cls._validate_exact_checkpoint_value(f"{label}.{key}", state[key], current_value)

        last_epoch = cls._require_nonnegative_int(f"{label}.last_epoch", state["last_epoch"])
        step_count = cls._require_nonnegative_int(f"{label}._step_count", state["_step_count"])
        if step_count != last_epoch + 1:
            raise ValueError(
                f"Population checkpoint {label}._step_count must equal last_epoch + 1; "
                f"checkpoint={step_count}, expected={last_epoch + 1}."
            )
        for key in ("_is_initial", "_get_lr_called_within_step"):
            value = state[key]
            if type(value) is not bool or value is not False:
                raise ValueError(f"Population checkpoint {label}.{key} must be false outside a scheduler step.")

        last_learning_rates = state["_last_lr"]
        if not isinstance(last_learning_rates, list) or len(last_learning_rates) != len(optimizer_learning_rates):
            raise ValueError(
                f"Population checkpoint {label}._last_lr must be a list with " f"{len(optimizer_learning_rates)} optimizer-group entries."
            )
        for index, (value, optimizer_value) in enumerate(zip(last_learning_rates, optimizer_learning_rates, strict=True)):
            value_label = f"{label}._last_lr[{index}]"
            if type(value) is not float:
                raise ValueError(f"Population checkpoint {value_label} must be a float; got {type(value).__name__}.")
            learning_rate = cls._require_finite_real(value_label, value)
            if learning_rate < 0.0:
                raise ValueError(f"Population checkpoint {value_label} must be non-negative; got {learning_rate}.")
            if learning_rate != optimizer_value:
                raise ValueError(
                    f"Population checkpoint {value_label} must match optimizer group {index} lr; "
                    f"scheduler={learning_rate}, optimizer={optimizer_value}."
                )

    @classmethod
    def _validate_optimizer_update_history(
        cls, checkpoint: Mapping[str, Any], *, optimizer: torch.optim.Optimizer, scheduler_initial_epoch: int | None
    ) -> None:
        """Correlate source-recorded gradient participation with actual lazy optimizer state."""
        updates = cls._require_nonnegative_int("training_step_counter", checkpoint["training_step_counter"])
        counts = checkpoint["optimizer_parameter_updates"]
        groups, state = checkpoint["optimizer"]["param_groups"], checkpoint["optimizer"]["state"]
        if type(counts) is not list or len(counts) != sum(len(group["params"]) for group in groups):
            raise ValueError("Optimizer parameter update history must match the configured topology")
        for count in counts:
            cls._require_nonnegative_int("optimizer parameter updates", count)
            if count > updates:
                raise ValueError("Parameter updates exceed the learner update ledger")
        if sum(counts) < updates:
            raise ValueError("Successful learner updates require actual optimized parameter participation")
        offset = 0
        for group in groups:
            keys = cls._optimizer_parameter_state_keys(optimizer, group)
            for parameter_id in group["params"]:
                count = counts[offset]
                offset += 1
                if keys and ((count > 0) != (parameter_id in state)):
                    raise ValueError("Optimizer lazy state disagrees with recorded parameter participation")
                if count > 0 and "step" in keys:
                    # Actual scalar float32 +1 counters saturate at 2**24; this
                    # is repeated-add evolution, not a one-shot cast of count.
                    if float(state[parameter_id]["step"].item()) != min(count, 2**24):
                        raise ValueError("Optimizer step disagrees with recorded parameter participation")
        if checkpoint["scheduler"] is not None:
            if scheduler_initial_epoch is None:
                raise RuntimeError("Scheduler is missing its genuine constructor baseline")
            if checkpoint["scheduler"]["last_epoch"] != scheduler_initial_epoch + updates:
                raise ValueError("Scheduler epoch disagrees with the learner update ledger")

    def _require_compiled_reward_transform(self) -> None:
        """A live head, its population and its compiled identity must still agree."""
        expected = self._compiled_reward_transform
        if (
            self._learner.reward_transform != expected
            or self.learner_config.reward_transform != expected
            or self.env.level.learner.reward_transform != expected
            or self.env.universe.get_level(self.env.level_name).learner.reward_transform != expected
        ):
            raise ValueError("Live reward_transform differs from the selected compiled learner")

    @classmethod
    def _validate_reward_transform(cls, state: object, *, learner: LearnerConfig, updates: int) -> RewardScale | None:
        """Validate the receiving learner's target units and the sample count since the scale began."""
        fields = cls._require_exact_mapping("reward_transform", state, frozenset({"policy", "scale"}))
        cls._validate_exact_checkpoint_value("reward_transform.policy", fields["policy"], learner.reward_transform.model_dump())
        if learner.reward_transform.type != "running_scale":
            if fields["scale"] is not None:
                raise ValueError("reward_transform.scale must be null without running scaling")
            return None
        scale = cls._require_exact_mapping("reward_transform.scale", fields["scale"], frozenset({"count", "sum_squares", "origin_updates"}))
        origin = cls._require_nonnegative_int("reward_transform.scale.origin_updates", scale["origin_updates"])
        if origin > updates:
            raise ValueError("reward_transform.scale.origin_updates exceeds the learner update count")
        count = cls._require_nonnegative_int("reward_transform.scale.count", scale["count"])
        replay = learner.replay
        minimum = maximum = (updates - origin) * replay.batch_size
        if replay.type in ("sequential_uniform", "sequential_prioritized"):
            length = learner.update.sequence_length
            assert length is not None
            maximum *= length
            if replay.sequence_mode == "fixed_full":
                minimum = maximum
        if not minimum <= count <= maximum:
            raise ValueError("reward_transform.scale.count is inconsistent with the learner updates and replay geometry")
        squares = scale["sum_squares"]
        # Each finite float32 reward has magnitude below 2**128. An empty history must sum to zero.
        if type(squares) is not float or not math.isfinite(squares) or not 0 <= squares <= count * 2**256:
            raise ValueError("reward_transform.scale.sum_squares must be a finite float consistent with the sample count")
        return RewardScale(count, squares, origin)

    def _validate_checkpoint_state(self, checkpoint: Mapping[str, object]) -> RewardScale | None:
        """
        Validate a complete population checkpoint without mutating runtime state.

        Args:
            checkpoint: State dictionary from get_checkpoint_state()

        Raises:
            ValueError: If the payload or universe identity is not exactly current
        """
        if not isinstance(checkpoint, Mapping):
            raise ValueError(f"Population checkpoint payload must be a mapping; got {type(checkpoint).__name__}.")

        # The version is the first artifact gate. A previous-format payload is not
        # inspected for keys or nested state because its entire shape is invalid.
        checkpoint_version = checkpoint.get("version")
        if type(checkpoint_version) is not int or checkpoint_version != POPULATION_CHECKPOINT_FORMAT_VERSION:
            raise ValueError(
                "Unsupported population checkpoint version: "
                f"checkpoint={checkpoint_version!r}, expected={POPULATION_CHECKPOINT_FORMAT_VERSION}. "
                "Regenerate the checkpoint with the current compact observation ABI."
            )

        checkpoint_keys = set(checkpoint)
        if checkpoint_keys != POPULATION_CHECKPOINT_KEYS:
            missing = sorted(POPULATION_CHECKPOINT_KEYS - checkpoint_keys)
            unknown = sorted(checkpoint_keys - POPULATION_CHECKPOINT_KEYS)
            raise ValueError(
                "Population checkpoint key set mismatch: "
                f"missing={missing}, unknown={unknown}. "
                "This checkpoint payload is no longer supported; retrain from scratch."
            )

        self._require_compiled_reward_transform()
        current_obs_dim = self.env.observation_dim
        token_obs_dim = self.token_spec.total_dims
        if current_obs_dim != token_obs_dim:
            raise ValueError(
                "Current environment observation_dim must equal token_spec.total_dims before checkpoint state can be applied: "
                f"observation_dim={current_obs_dim}, token_spec.total_dims={token_obs_dim}."
            )
        if self._obs_dim != current_obs_dim:
            raise ValueError(
                "Current population obs_dim must equal the environment compact observation width before checkpoint state can be applied: "
                f"population={self._obs_dim}, environment={current_obs_dim}."
            )

        metadata = checkpoint["universe_metadata"]
        if not isinstance(metadata, Mapping):
            raise ValueError(
                "Population universe_metadata must be a mapping with the exact current key set; " f"got {type(metadata).__name__}."
            )

        metadata_keys = set(metadata)
        if metadata_keys != POPULATION_UNIVERSE_METADATA_KEYS:
            missing = sorted(POPULATION_UNIVERSE_METADATA_KEYS - metadata_keys)
            unknown = sorted(metadata_keys - POPULATION_UNIVERSE_METADATA_KEYS)
            raise ValueError(
                "Population universe_metadata key set mismatch: "
                f"missing={missing}, unknown={unknown}. "
                "This checkpoint payload is no longer supported; retrain from scratch."
            )

        # Validate universe identity before mutating any population state.
        checkpoint_observation_hash = metadata["observation_schema_hash"]
        if not isinstance(checkpoint_observation_hash, str):
            raise ValueError("Population universe_metadata.observation_schema_hash must be a string.")
        current_observation_hash = self.env.level.observation_schema_hash
        if checkpoint_observation_hash != current_observation_hash:
            raise ValueError(
                "Checkpoint observation_schema_hash mismatch: "
                f"checkpoint={str(checkpoint_observation_hash)[:16]}..., "
                f"current={current_observation_hash[:16]}.... "
                "The selected level's observation semantics changed; retrain or load the exact compiled level."
            )
        checkpoint_action_dim = self._require_nonnegative_int("universe_metadata.action_dim", metadata["action_dim"])
        if checkpoint_action_dim != self.action_dim:
            raise ValueError(
                "Checkpoint action_dim mismatch: "
                f"checkpoint={checkpoint_action_dim!r}, current={self.action_dim}. "
                "The action ABI changed; retrain or load the exact compiled level."
            )
        checkpoint_state_names = metadata["agent_state_names"]
        current_state_names = list(self.env.vfs_registry.agent_state_names)
        if type(checkpoint_state_names) is not list or any(type(name) is not str for name in checkpoint_state_names):
            raise ValueError("Population universe_metadata.agent_state_names must be a list of strings.")
        if checkpoint_state_names != current_state_names:
            raise ValueError(
                "Checkpoint agent state roster mismatch: "
                f"checkpoint={checkpoint_state_names!r}, current={current_state_names!r}. "
                "Cannot load checkpoint trained on a different agent state layout."
            )

        # Validate obs_dim matches.
        #
        # This was a WARNING that then proceeded to load_state_dict anyway. That was already
        # wrong — a differing obs_dim means the first Linear layer has a different in_features
        # and the load either raises with a shape message that names neither cause, or (for a
        # recurrent net, whose encoders are sized per BLOCK) succeeds against a layout the
        # weights were never trained on.
        #
        # This is deliberately a narrow dimensional guard. The outer checkpoint-identity gate
        # compares semantic hashes, including the compiled static identity changed by a meter's
        # range_type. Every admitted meter normalization occupies the same fixed two-lane block,
        # so changing range_type alone does not change obs_dim. The count check above can still
        # pass while another token capacity or payload-width change alters the serialized tensor;
        # this inner check catches only that shape mismatch.
        checkpoint_obs_dim = self._require_nonnegative_int("universe_metadata.obs_dim", metadata["obs_dim"])
        if checkpoint_obs_dim != current_obs_dim:
            raise ValueError(
                f"Checkpoint obs_dim mismatch: checkpoint has {checkpoint_obs_dim}, "
                f"current env has {current_obs_dim}.\n"
                "  Cause: compiled token capacity or payload width differs from the universe "
                "this checkpoint was trained on.\n"
                "  Rule: this inner guard checks serialized tensor dimensions only; the outer "
                "checkpoint-identity gate handles semantic changes. Retrain, or load against "
                "the universe the checkpoint names."
            )

        scheduler_state = checkpoint["scheduler"]
        if (self.scheduler is None) != (scheduler_state is None):
            raise ValueError(
                "Population checkpoint scheduler nullability mismatch: "
                f"checkpoint_has_scheduler={scheduler_state is not None}, "
                f"current_has_scheduler={self.scheduler is not None}."
            )

        for state_key in ("q_network", "optimizer", "target_network", "replay_buffer", "exploration_state"):
            if checkpoint[state_key] is None:
                raise ValueError(f"Population checkpoint {state_key} must contain state, got null.")

        replay_state = cast(Mapping[str, Any], checkpoint["replay_buffer"])
        self._require_current_replay_format(replay_state)
        self._require_nonnegative_int("total_steps", checkpoint["total_steps"])
        updates = self._require_nonnegative_int("training_step_counter", checkpoint["training_step_counter"])
        self._validate_network_checkpoint_state("q_network", checkpoint["q_network"], self.q_network.state_dict())
        self._validate_network_checkpoint_state("target_network", checkpoint["target_network"], self.target_network.state_dict())
        optimizer_learning_rates = self._validate_optimizer_checkpoint_state(
            "optimizer",
            checkpoint["optimizer"],
            self.optimizer,
            allow_learning_rate_change=self.scheduler is not None,
        )
        if self.scheduler is not None:
            self._validate_scheduler_checkpoint_state("scheduler", scheduler_state, self.scheduler, optimizer_learning_rates)
        self._validate_optimizer_update_history(checkpoint, optimizer=self.optimizer, scheduler_initial_epoch=self._scheduler_initial_epoch)
        return self._validate_reward_transform(checkpoint["reward_transform"], learner=self.learner_config, updates=updates)

    def _validate_checkpoint_replay(self, checkpoint: Mapping[str, Any], *, current_obs_dim: int) -> Any:
        """Let the real replay owner validate under its own idle/device admission."""
        replay_state = cast(Mapping[str, Any], checkpoint["replay_buffer"])
        self._require_current_replay_format(replay_state)
        validated_replay: Any = self.replay_buffer.validate_serialized(replay_state, expected_obs_dim=current_obs_dim)
        if self.use_per and not self.is_recurrent:
            self._validate_per_configuration(replay_state)
            replay = self.learner_config.replay
            assert replay.type == "prioritized"
            if self._replay_setup is not None and replay_state["sampling_mode"] != replay.sampling_mode:
                raise ValueError("Restored flat replay sampler mode disagrees with the learner")
        if self.is_recurrent and self.use_per:
            ledger = checkpoint["clock_ledger"]
            if not isinstance(ledger, Mapping) or replay_state["priority_state"]["completed_episodes"] != ledger.get(
                "completed_batch_episodes"
            ):
                raise ValueError("Sequential replay beta clock must equal the restored completed batch episodes")
        return validated_replay

    def _checkpoint_clocks(self, checkpoint: Mapping[str, Any], *, world_ids: tuple[str, ...]) -> tuple[ClockLedger, Any]:
        raw = self._require_exact_mapping("clock_ledger", checkpoint["clock_ledger"], frozenset(asdict(ClockLedger())))
        ledger = ClockLedger(**{key: self._require_nonnegative_int(f"clock_ledger.{key}", value) for key, value in raw.items()})
        ledger.validate_settled(world_count=len(world_ids))
        origin = checkpoint["optimizer_update_origin"]
        prior_updates = 0
        if origin is not None:
            fields = self._require_exact_mapping("optimizer update origin", origin, frozenset({"curiosity_epoch", "lifetime_updates"}))
            prior_updates = self._require_nonnegative_int("lifetime updates at transfer", fields["lifetime_updates"])
            epoch = self._require_nonnegative_int("optimizer transfer epoch", fields["curiosity_epoch"])
            bank = checkpoint["exploration_state"]["bank"]
            if not isinstance(bank, Mapping):
                raise ValueError("Learner optimizer origin requires the matching curiosity transfer epoch")
            reset = bank.get("learning_reset_origin")
            if (
                not isinstance(reset, Mapping)
                or not epoch
                or epoch != bank["curiosity_epoch"]
                or self._require_nonnegative_int("previous curiosity epoch", reset.get("previous_epoch")) + 1 != epoch
            ):
                raise ValueError("Learner optimizer origin requires the matching curiosity transfer epoch")
            completion = bank["completion"]
            if prior_updates != ledger.optimizer_updates and (
                bank["bank_phase"] == "initial"
                or (completion is not None and reset["boundary"] == completion["original_accepted_identity"])
            ):
                raise ValueError("Learner optimizer history changed at transfer boundary")
        if (
            ledger.vector_ticks != checkpoint["total_steps"]
            or ledger.optimizer_updates != prior_updates + checkpoint["training_step_counter"]
        ):
            raise ValueError("Population counters disagree with the complete clock ledger")
        progress = copy.deepcopy(checkpoint["vector_step_progress"])
        if progress is None:
            if any(asdict(ledger).values()):
                raise ValueError("Only genuine fresh INITIAL has no vector progress")
            return ledger, progress
        record = self._require_exact_mapping(
            "vector_step_progress", progress, frozenset({"vector_tick", "status", "last_reached_stage", "accepted_identity"})
        )
        if record["status"] != "completed" or record["last_reached_stage"] != "completed":
            raise ValueError("Failed or in-progress work cannot enter a healthy native restore")
        if type(record["vector_tick"]) is not int or record["vector_tick"] != ledger.vector_ticks or ledger.vector_ticks < 1:
            raise ValueError("Completed progress must name the reached parent vector tick")
        accepted = self._require_exact_mapping(
            "accepted_identity", record["accepted_identity"], frozenset({"batch_episode", "world_ids", "world_episode_seqs"})
        )
        self._require_nonnegative_int("accepted batch", accepted["batch_episode"])
        ids, seqs = cast(list[Any], accepted["world_ids"]), cast(list[Any], accepted["world_episode_seqs"])
        if (
            type(ids) is not list
            or len(ids) != self.num_agents
            or any(type(item) is not str for item in ids)
            or len(set(ids)) != len(ids)
            or set(ids) != set(world_ids)
        ):
            raise ValueError("Progress requires actual portable world membership")
        if type(seqs) is not list or len(seqs) != self.num_agents or any(type(item) is not int or item < 1 for item in seqs):
            raise ValueError("Progress requires actual positive accepted world sequences")
        return ledger, progress

    def validate_native_checkpoint_data(self, checkpoint: Mapping[str, Any], *, mode: str) -> None:
        """Validate portable POP data without preparing a runtime/BANK installation.

        This is not an ENV boundary attestation. Runtime native validation and
        cross-owner history correlation remain the genuine composed restore's work.
        """
        self._require_operation_idle()
        with process_rng_domain().admission(lineage=None):
            world_ids = self.env.world_ids
            with self._native_device_scope(checkpoint):
                self._validate_native_population_fields(checkpoint, mode=mode, world_ids=world_ids)
            self._validate_checkpoint_replay(checkpoint, current_obs_dim=self.env.observation_dim)

    def _validate_native_population_fields(
        self, checkpoint: Mapping[str, Any], *, mode: str, world_ids: tuple[str, ...]
    ) -> RewardScale | None:
        if mode not in {"initial", "completed_boundary"}:
            raise ValueError("Unsupported native population boundary mode")
        reward_scale = self._validate_checkpoint_state(checkpoint)
        ledger, progress = self._checkpoint_clocks(checkpoint, world_ids=world_ids)
        if (mode == "initial") != (progress is None):
            raise ValueError("Native boundary kind disagrees with population progress")
        runtime_state = checkpoint["exploration_state"]
        if not isinstance(runtime_state, Mapping):
            raise ValueError("Native population requires exploration runtime state")
        cadence = self._require_exact_mapping("exploration cadence", runtime_state.get("cadence"), frozenset({"schema", "last_committed"}))
        if cadence["schema"] != "parent-global-epsilon-cadence-v1":
            raise ValueError("Unsupported native population cadence")
        committed = cadence["last_committed"]
        if mode == "initial":
            if committed is not None:
                raise ValueError("INITIAL cannot contain a committed batch")
        else:
            last = self._require_exact_mapping(
                "last committed cadence",
                committed,
                frozenset({"batch_episode", "completion_content", "epsilon_before", "epsilon_after"}),
            )
            batch = self._require_nonnegative_int("last committed batch", last["batch_episode"])
            if ledger.completed_batch_episodes < 1 or batch != progress["accepted_identity"]["batch_episode"]:
                raise ValueError("Completed native cadence disagrees with population progress")
        return reward_scale

    def capture_native_checkpoint_data(self, *, mode: str, defer_rows: bool = False) -> dict[str, Any]:
        """Own a snapshot independent of subsequent live tensor/optimizer updates."""
        state = self._checkpoint_state(defer_rows=defer_rows and mode == "completed_boundary")
        # Replay already owns a detached CPU copy. Deep copy only the mutable
        # learner and exploration data while their devices are admitted.
        replay = state.pop("replay_buffer")
        with self._native_device_scope(state):
            state = copy.deepcopy(state)
        state["replay_buffer"] = replay
        if isinstance(replay, CapturedRows):
            # Newly copied physical slots were checked under replay custody.
            # Validate the population and captured program before retaining it.
            self._require_current_replay_format(replay.header)
            if replay.header["reward_layout"] != self._reward_layout.describe():
                raise ValueError("Captured replay has a different reward layout")
            with process_rng_domain().admission(lineage=None):
                with self._native_device_scope(state):
                    self._validate_native_population_fields(
                        dict(state, replay_buffer=replay.header), mode=mode, world_ids=self.env.world_ids
                    )
        else:
            self.validate_native_checkpoint_data(state, mode=mode)
        if not self._same_replay_state(state["exploration_state"]["cadence"], self._parent_cadence):
            raise ValueError("Snapshot cadence differs from the actual population commitment")
        return state

    def _native_owner_identities(self) -> tuple[object, ...]:
        return (
            self,
            self._learner,
            self.env,
            self.exploration,
            self.curriculum,
            self.q_network,
            self.target_network,
            self.optimizer,
            self.scheduler,
            self.replay_buffer,
            *self.q_network.parameters(),
            *self.target_network.parameters(),
            *(parameter for group in self.optimizer.param_groups for parameter in group["params"]),
        )

    def validate_native_restore_plan(self, *, plan: NativePopulationData, owner: object) -> None:
        """Pure owner/data association check; C3 must separately authorize publication."""
        if type(plan) is not NativePopulationData:
            raise ValueError("Foreign native population data")
        record = self._native_population_data.get(plan)
        if record is None or record["pid"] != os.getpid() or record["thread"] != threading.get_ident():
            raise ValueError("Foreign, consumed or cross-execution native population data")
        current = self._native_owner_identities()
        if len(current) != len(record["owners"]) or any(a is not b for a, b in zip(current, record["owners"], strict=True)):
            raise ValueError("Native population receiving owners changed")
        if not any(owner is candidate for candidate in (self, self.replay_buffer, self.curriculum, self.env)):
            raise ValueError("Native data does not belong to this child owner")
        if record["revision"] != self._checkpoint_revision:
            raise ValueError("Stale native population data")
        self._require_compiled_reward_transform()
        if (
            self._failed_step
            or self._owned_reset_pending
            or self._vector_steps
            or self._step_active
            or self._accepted is not None
            or self._pending_batch_commit is not None
        ):
            raise ValueError("Native population receiver is no longer healthy and fresh")

    def native_replay_restore_state(self, *, plan: NativePopulationData) -> dict[str, Any]:
        """Return owned transport for genuine replay staging, never install permission."""
        self.validate_native_restore_plan(plan=plan, owner=self.replay_buffer)
        return copy.deepcopy(self._native_population_data[plan]["checkpoint"]["replay_buffer"])

    @contextmanager
    def _native_device_scope(self, checkpoint: Mapping[str, Any]) -> Iterator[tuple[int, ...]]:
        """Pin every source/destination tensor device before native data copying."""
        devices: set[int] = set()
        pending: list[object] = [checkpoint, self.q_network.state_dict(), self.target_network.state_dict(), self.optimizer.state_dict()]
        pending.extend([self.current_epsilons, self.scheduler.state_dict() if self.scheduler is not None else None])
        seen: set[int] = set()
        while pending:
            value = pending.pop()
            if id(value) in seen:
                continue
            seen.add(id(value))
            if isinstance(value, torch.Tensor) and value.device.type == "cuda":
                if value.device.index is None:
                    raise ValueError("Native tensor preparation requires indexed CUDA devices")
                devices.add(value.device.index)
            elif isinstance(value, Mapping):
                pending.extend(value.values())
            elif isinstance(value, (tuple, list)):
                pending.extend(value)
        inventory, domain = tuple(sorted(devices)), process_rng_domain()
        with domain.admission(lineage=None) as gate:
            for index in inventory:
                gate.resolve_cuda(torch.device("cuda", index))
            if self._native_participant is None:
                self._native_participant = domain.register(
                    owner=self, cuda_devices=inventory, entrypoints=frozenset({"prepare", "install"})
                )
            else:
                gate.enroll(participant=self._native_participant, cuda_devices=inventory)
            with domain.device_invocation(
                participant=self._native_participant, operation_kind="prepare", lineage=None, cuda_devices=inventory
            ):
                yield inventory

    def prepare_native_checkpoint_data(self, checkpoint: Mapping[str, Any], *, mode: str) -> NativePopulationData:
        """Materialize owned data under genuine device preparation custody."""
        with process_rng_domain().admission(lineage=None):
            self._require_operation_idle()
            if self.env.world_phase != "fresh-bound":
                raise ValueError("Native data preparation requires the genuine fresh-bound receiver")
            world_ids = self.env.world_ids
            with self._native_device_scope(checkpoint) as inventory:
                plan = self._prepare_native_checkpoint_data(checkpoint, mode=mode, world_ids=world_ids)
                self._native_population_data[plan]["devices"] = inventory
            try:
                self._validate_checkpoint_replay(self._native_population_data[plan]["checkpoint"], current_obs_dim=self.env.observation_dim)
            except BaseException:
                del self._native_population_data[plan]
                raise
            _NATIVE_DATA_ISSUERS[plan] = weakref.ref(self)
        return plan

    def _prepare_native_checkpoint_data(
        self, checkpoint: Mapping[str, Any], *, mode: str, world_ids: tuple[str, ...]
    ) -> NativePopulationData:
        """Stage native model data without replacing any bound owner or preparing BANK.

        Replay still needs its own data staging; C3 correlation, world authority,
        runtime installation and the fixed finalizer are deliberately separate.
        """
        self._require_operation_idle()
        if (
            self._accepted is not None
            or self._failed_step
            or self._owned_reset_pending
            or self._vector_steps
            or self._pending_batch_commit is not None
        ):
            raise ValueError("Native data preparation requires the genuine fresh-bound receiver")
        revision, owners = self._checkpoint_revision, self._native_owner_identities()
        owned = copy.deepcopy(checkpoint)
        reward_scale = self._validate_native_population_fields(owned, mode=mode, world_ids=world_ids)
        ledger, progress = self._checkpoint_clocks(owned, world_ids=world_ids)
        q, target, optimizer, scheduler = copy.deepcopy((self.q_network, self.target_network, self.optimizer, self.scheduler))
        q.load_state_dict(owned["q_network"])
        target.load_state_dict(owned["target_network"])
        optimizer.load_state_dict(owned["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(owned["scheduler"])
        # Rebind candidate optimizer payload to the EXISTING receiving Parameters.
        # Nothing in this preparation changes the live optimizer or its groups.
        parameters = {
            staged: receiving
            for staged_group, receiving_group in zip(optimizer.param_groups, self.optimizer.param_groups, strict=True)
            for staged, receiving in zip(staged_group["params"], receiving_group["params"], strict=True)
        }
        optimizer_state = copy.copy(optimizer.state)
        optimizer_state.clear()
        for parameter, state in optimizer.state.items():
            optimizer_state[parameters[parameter]] = state
        optimizer_groups = [
            dict(group, params=[parameters[parameter] for parameter in group["params"]]) for group in optimizer.param_groups
        ]
        epsilons = torch.full_like(self.current_epsilons, owned["exploration_state"]["selector"]["epsilon"])
        plan = NativePopulationData()
        self._native_population_data[plan] = {
            "pid": os.getpid(),
            "thread": threading.get_ident(),
            "revision": revision,
            "owners": owners,
            "checkpoint": owned,
            "replay_setup": (
                self._restored_replay_setup(owned, ledger.vector_ticks) if self.use_per and not self.is_recurrent else self._replay_setup
            ),
            "mode": mode,
            "ledger": ledger,
            "progress": progress,
            "q_state": q.state_dict(),
            "target_state": target.state_dict(),
            "optimizer_state": optimizer_state,
            "optimizer_groups": optimizer_groups,
            "parameter_updates": tuple(owned["optimizer_parameter_updates"]),
            "reward_scale": reward_scale,
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "copies": tuple(zip(self.q_network.state_dict(keep_vars=True).values(), q.state_dict().values(), strict=True))
            + tuple(zip(self.target_network.state_dict(keep_vars=True).values(), target.state_dict().values(), strict=True)),
            "epsilons": epsilons,
            "epsilon_entries": tuple(epsilons.unbind()),
            "published": False,
        }
        try:
            self.validate_native_restore_plan(plan=plan, owner=self)
        except BaseException:
            del self._native_population_data[plan]
            raise
        return plan

    @staticmethod
    def native_exploration_restore_mode(*, state: Mapping[str, Any], boundary_mode: str) -> str:
        """Correlate the child's saved phase with the parent's actual world boundary."""
        if boundary_mode not in {"initial", "completed_boundary"}:
            raise ValueError("Unknown native world boundary mode")
        if not isinstance(state, Mapping) or "bank" not in state or not isinstance(state["bank"], Mapping):
            raise ValueError("Native runtime requires a saved BANK")
        bank = state["bank"]
        if "bank_phase" not in bank:
            raise ValueError("Native runtime requires a saved BANK phase")
        phase = bank["bank_phase"]
        if phase == boundary_mode:
            return boundary_mode
        raise ValueError("Native world boundary disagrees with saved BANK phase")

    @contextmanager
    def native_restore_cadence(self, *, plan: NativePopulationData, prepared: Any) -> Iterator[None]:
        self._require_operation_idle()
        self.validate_native_restore_plan(plan=plan, owner=self)
        record = self._native_population_data[plan]
        state = record["checkpoint"]["exploration_state"]
        child_mode = self.native_exploration_restore_mode(state=state, boundary_mode=record["mode"])
        self._preparing_checkpoint = state["cadence"], child_mode, prepared
        try:
            yield
        finally:
            self._preparing_checkpoint = None

    def validate_native_parent_restore(self, *, plan: NativePopulationData, prepared: Any, curiosity_state: Any) -> None:
        self.validate_native_restore_plan(plan=plan, owner=self)
        record, world = self._native_population_data[plan], prepared.state
        ledger, progress = record["ledger"], record["progress"]
        expected = record["checkpoint"]["exploration_state"]
        bank_history = expected["bank"]
        if not self._same_replay_state(curiosity_state, bank_history):
            raise ValueError("BANK restore differs from the owned native population plan")
        self._validate_world_progress(world, ledger, progress, expected, mode=record["mode"])

    def validate_observer_checkpoint(self, checkpoint: Mapping[str, Any], *, world: Mapping[str, Any], curiosity_consumed: bool) -> None:
        """Correlate a validated world snapshot with the saved learner without installing training state.

        An observer validates what it consumes. Only a ``source_snapshot`` viewer reads the saved
        curiosity BANK, so only it reconstructs that state, which is bound to the device the run
        trained on. A ``fresh`` viewer builds its own curiosity; the BANK's counters still
        correlate with the world history below, which does not depend on device.
        """
        if world["kind"] == "INITIAL":
            mode = "initial"
        elif world["kind"] == "COMPLETED":
            mode = "completed_boundary"
        else:
            raise ValueError("Unknown observer checkpoint world kind")
        self.validate_native_checkpoint_data(checkpoint, mode=mode)
        exploration = checkpoint["exploration_state"]
        if curiosity_consumed:
            self.exploration.validate_restore_data(
                state=exploration, mode=self.native_exploration_restore_mode(state=exploration, boundary_mode=mode)
            )
        ledger, progress = self._checkpoint_clocks(checkpoint, world_ids=self.env.world_ids)
        self._validate_world_progress(world, ledger, progress, exploration, mode=mode)

    @staticmethod
    def _validate_native_predictor_history(ledger: ClockLedger, bank: Mapping[str, Any]) -> None:
        """Correlate the parent's lifetime receipt totals with the authenticated BANK history."""
        from townlet.exploration.curiosity_checkpoint import native_ledger

        strategy = bank["policy"]["authored_parameters"]["learner_intrinsic"]["strategy"]
        keys = ("admitted_rows", "optimizer_updates", "dropped_rows")
        totals = dict.fromkeys(keys, 0)

        if strategy in ("rnd", "adaptive_rnd", "icm"):
            if bank["descriptor"]["scope"] == "shared":
                counters, _, _ = native_ledger(bank["shared_backend"]["native"], strategy)
                totals = {key: counters[key] for key in keys}
            else:
                for world in bank["worlds"]:
                    counters, _, _ = native_ledger(world["backend"]["backend"], strategy)
                    for key in keys:
                        totals[key] += counters[key]
        if (
            ledger.predictor_admitted_rows != totals["admitted_rows"]
            or ledger.predictor_consumed_minibatches != totals["optimizer_updates"]
            or ledger.predictor_dropped_rows != totals["dropped_rows"]
        ):
            raise ValueError("Native population predictor clocks disagree with BANK service history")

    def _validate_world_progress(
        self, world: Mapping[str, Any], ledger: ClockLedger, progress: Any, exploration: Mapping[str, Any], *, mode: str
    ) -> None:
        curiosity_state = exploration["bank"]
        self._validate_native_predictor_history(ledger, curiosity_state)
        serviced = sum(
            self._require_nonnegative_int("world service position", record["cursor"]["cumulative_service_position"])
            for record in curiosity_state["worlds"]
        )
        if serviced != ledger.eligible_transitions:
            raise ValueError("Native eligible transitions disagree with actual BANK world service positions")
        if world["next_batch_episode"] != ledger.completed_batch_episodes:
            raise ValueError("World successor differs from actual completed population count")
        if mode == "initial":
            if world["kind"] != "INITIAL" or world["last_closed_episode"] is not None:
                raise ValueError("INITIAL population requires INITIAL world history")
        else:
            last, cadence = world["last_closed_episode"], exploration["cadence"]["last_committed"]
            if world["kind"] != "COMPLETED" or last is None:
                raise ValueError("Completed population requires completed world history")
            identity = {key: last[key] for key in ("batch_episode", "world_ids", "world_episode_seqs")}
            if identity != progress["accepted_identity"] or last["batch_episode"] != cadence["batch_episode"]:
                raise ValueError("Native vector progress/cadence disagree with the last closed world episode")
            if not self._same_replay_state(last["completion_content"], cadence["completion_content"]):
                raise ValueError("Native cadence differs from actual completed world content")

    def install_native_model_data(self, *, plan: NativePopulationData, attempt: Any, restored: Any) -> None:
        from townlet.environment.restore_attempt import validate_restore_finalizer

        self.validate_native_restore_plan(plan=plan, owner=self)
        validate_restore_finalizer(attempt=attempt, owner=self, restored=restored)
        record, domain = self._native_population_data[plan], process_rng_domain()
        if record["published"]:
            raise ValueError("Native model data already published")
        if self.exploration.epsilon != record["checkpoint"]["exploration_state"]["selector"]["epsilon"]:
            raise ValueError("Installed runtime epsilon differs from the staged selection inputs")
        with domain.admission(lineage=None):
            with domain.device_invocation(
                participant=self._native_participant, operation_kind="install", lineage=None, cuda_devices=record["devices"]
            ) as operation:
                self.validate_native_restore_plan(plan=plan, owner=self)
                validate_restore_finalizer(attempt=attempt, owner=self, restored=restored)
                try:
                    with torch.no_grad():
                        for receiving, incoming in record["copies"]:
                            receiving.copy_(incoming)
                    self.optimizer.state, self.optimizer.param_groups = record["optimizer_state"], record["optimizer_groups"]
                    self._optimizer_parameter_updates = record["parameter_updates"]
                    self._learner.reward_scale = record["reward_scale"]
                    if self.scheduler is not None:
                        self.scheduler.load_state_dict(record["scheduler_state"])
                    self.current_epsilons = record["epsilons"]
                    for index, epsilon in enumerate(record["epsilon_entries"]):
                        self.runtime_registry.set_epsilon(agent_idx=index, epsilon=epsilon)
                    self.total_steps = record["ledger"].vector_ticks
                    self.training_step_counter = record["checkpoint"]["training_step_counter"]
                    self._optimizer_update_origin = record["checkpoint"]["optimizer_update_origin"]
                    self._clock_ledger, self._vector_step_progress = record["ledger"], record["progress"]
                    self._parent_cadence = record["checkpoint"]["exploration_state"]["cadence"]
                    self._replay_setup = record["replay_setup"]
                    self._last_beta_tick, self._bound_replay, self._replay_was_loaded = self.total_steps, self.replay_buffer, True
                    self._constructor_replay, self._constructor_replay_state, self._last_readiness = None, None, None
                except BaseException as error:
                    self._failed_step = True
                    domain.poison(operation=operation, error=error)
                    raise
        record["published"] = True

    def finish_native_checkpoint_data(self, *, plan: NativePopulationData, attempt: Any, restored: Any) -> None:
        from townlet.environment.restore_attempt import validate_restore_finalizer

        self.validate_native_restore_plan(plan=plan, owner=self)
        validate_restore_finalizer(attempt=attempt, owner=self, restored=restored)
        if not self._native_population_data[plan]["published"]:
            raise ValueError("Native model publication has not completed")
        self._flat_per_installation = self._flat_per_storage_identity(self.replay_buffer)
        self._clock_ledger_restore_unavailable = False
        self._checkpoint_revision += 1
        del self._native_population_data[plan]
        del _NATIVE_DATA_ISSUERS[plan]

    # ------------------------------------------------------------------ #
    # Cross-universe token-net load
    # ------------------------------------------------------------------ #
    def load_token_network_cross_universe(self, source_q_network_state: dict[str, torch.Tensor]) -> TokenRosterReport:
        """Transfer the overlapping online weights and reset destination learning at a settled boundary."""
        if not self.is_token_native:
            raise ValueError("Cross-universe transfer requires brain.encoder.type=token_set")
        return self.env.transfer_token_network(population=self, source_state=source_q_network_state)

    def _transfer_at_boundary(self, boundary: TokenTransferBoundary, source_state: dict[str, torch.Tensor]) -> TokenRosterReport:
        boundary.validate(role="population", owner=self)
        self._require_operation_idle()
        self._require_compiled_reward_transform()
        if self._failed_step or self._owned_reset_pending or self._pending_batch_commit is not None or self._vector_steps:
            raise ValueError("Unfinished or failed population work cannot transfer")
        self._step_active = True
        try:
            with self._native_device_scope(source_state) as devices:
                candidate = copy.deepcopy(self.q_network)
                report = load_token_network_state_by_type(candidate, source_state)
                incoming = candidate.state_dict()
                if any(not tensor.isfinite().all().item() for tensor in incoming.values()):
                    raise ValueError("Nonfinite cross-universe weights")
                copies = tuple(
                    (tensor, incoming[name])
                    for network in (self.q_network, self.target_network)
                    for name, tensor in network.state_dict(keep_vars=True).items()
                )
                optimizer, scheduler = OptimizerFactory.build(config=self.learner_config.optimizer, parameters=candidate.parameters())
                groups = [
                    dict(fresh, params=list(live["params"]))
                    for fresh, live in zip(optimizer.param_groups, self.optimizer.param_groups, strict=True)
                ]
                if (scheduler is None) != (self.scheduler is None):
                    raise ValueError("Transfer scheduler disagrees with destination configuration")
                if scheduler is None:
                    scheduler_state = None
                else:
                    scheduler_state = scheduler.state_dict()
                counts = tuple(0 for group in groups for _ in group["params"])
                origin = dict(lifetime_updates=self.clock_ledger.optimizer_updates, curiosity_epoch=0)
            self._require_compiled_reward_transform()
            epoch = self.exploration.reset_learning_for_transfer(boundary=boundary)
            origin["curiosity_epoch"] = epoch
            boundary.validate(role="population", owner=self)
            domain = process_rng_domain()
            with domain.device_invocation(
                participant=self._native_participant, operation_kind="install", lineage=None, cuda_devices=devices
            ):
                with torch.no_grad():
                    for receiving, value in copies:
                        receiving.copy_(value)
                    for parameter in self.q_network.parameters():
                        parameter.grad = None
                self.optimizer.state, self.optimizer.param_groups = optimizer.state, groups
                if scheduler_state is not None:
                    assert self.scheduler is not None
                    self.scheduler.load_state_dict(scheduler_state)
                self.target_network.eval()
                self.training_step_counter = 0
                self._learner.reward_scale = RewardScale.initial(self._learner.reward_transform, updates=0)
                self._optimizer_update_origin, self._optimizer_parameter_updates = origin, counts
                self._checkpoint_revision += 1
            return report
        finally:
            self._step_active = False

    def apply_artifact_transfer(
        self, source: TransferArtifact, *, parameter_policy: ParameterPolicy, state_policy: StatePolicy
    ) -> TransferReport:
        """Ask the owning world for a synchronous, settled artifact transfer."""
        return self.env.transfer_artifact(population=self, source=source, parameter_policy=parameter_policy, state_policy=state_policy)

    def _transfer_artifact_at_boundary(
        self, boundary: TokenTransferBoundary, source: TransferArtifact, *, parameter_policy: ParameterPolicy, state_policy: StatePolicy
    ) -> TransferReport:
        boundary.validate(role="population", owner=self)
        if not isinstance(source, TransferArtifact):
            raise TypeError("Transfer requires a verified TransferArtifact")
        if parameter_policy not in ("partial", "strict_complete") or state_policy not in ("fresh_target", "retain_compatible"):
            raise ValueError("Unknown artifact transfer policy")
        self._require_operation_idle()
        if self._failed_step or self._owned_reset_pending or self._pending_batch_commit is not None or self._vector_steps:
            raise ValueError("Unfinished or failed population work cannot transfer")
        universe = self.env.universe
        if self.brain_config != universe.get_level(self.env.level_name).brain:
            raise ValueError("Receiving brain differs from the compiled transfer identity")
        self._require_compiled_reward_transform()
        bank = self.exploration.checkpoint_state()["bank"]
        policy = universe.exploration_policy_for_level(self.env.level_name)
        if bank["policy"] != policy.to_dict():
            raise ValueError("Receiving curiosity policy differs from the selected compiled runtime")
        fresh = state_policy == "fresh_target"
        kind = bank["descriptor"]["provider_kind"]
        scope = bank["descriptor"]["scope"]
        self._step_active = True
        try:
            with self._native_device_scope({}) as devices:
                staged = prepare_transfer(source, universe, self.env.level_name, self.q_network, parameter_policy=parameter_policy)
                incoming = dict(staged.online.named_parameters())
                copies = []
                for network in (self.q_network, self.target_network):
                    parameters = dict(network.named_parameters())
                    if parameters.keys() != incoming.keys():
                        raise ValueError("Receiving parameter names differ from staged network")
                    for name, receiving in parameters.items():
                        value = incoming[name]
                        if (receiving.shape, receiving.dtype, receiving.device) != (value.shape, value.dtype, value.device):
                            raise ValueError(f"Receiving parameter geometry differs for {name}")
                        copies.append((receiving, value))
                if fresh:
                    optimizer, scheduler = OptimizerFactory.build(
                        config=self.learner_config.optimizer, parameters=staged.online.parameters()
                    )
                    groups = [
                        dict(group, params=list(live["params"]))
                        for group, live in zip(optimizer.param_groups, self.optimizer.param_groups, strict=True)
                    ]
                    if (scheduler is None) != (self.scheduler is None):
                        raise ValueError("Transfer scheduler disagrees with destination configuration")
                    if scheduler is None:
                        scheduler_state = None
                    else:
                        scheduler_state = scheduler.state_dict()
                    counts = tuple(0 for group in groups for _ in group["params"])
                    if self.is_recurrent:
                        hidden = cast(QNetwork, self.q_network).initial_hidden(self.num_agents, self.device)
                        episodes = [self._new_episode_container() for _ in range(self.num_agents)]
                    else:
                        hidden = None
                        episodes = []

            state = [
                StateDisposition("target_network", "recopied", "Copied staged online learned parameters."),
                StateDisposition("online_and_target_buffers", "retained", "Both networks keep the receiving universe context."),
                StateDisposition(
                    "world_and_lifetime_clocks", "retained", "World progress and lifetime work remain chargeable to this receiver."
                ),
                StateDisposition("epsilon_and_cadence", "retained", "The receiving selector remains bound to its committed batch history."),
                StateDisposition("process_rng", "retained", "Receiver RNG stays owned here. Fresh shared providers consume native draws."),
                StateDisposition("gradients", "reset", "The next learner step computes gradients for the installed parameters."),
            ]
            for owner, detail in (
                ("replay_and_readiness", "Replay contents and learner readiness"),
                ("optimizer_and_scheduler", "Optimizer moments and scheduler progress"),
                ("reward_scale", "Running target reward statistics"),
                ("local_learner_clock", "Learner updates since the optimizer origin"),
                ("rollout_and_hidden", "Recurrent fragments and per-lane rollout memory"),
                ("provider_learning_and_annealing", f"{scope} {kind} learning and intrinsic scale"),
                ("provider_tails", f"{scope} {kind} pending service"),
            ):
                state.append(StateDisposition(owner, "reset" if fresh else "retained", f"{detail} on the receiving owner."))
            state.append(StateDisposition("replay_sampler", "retained", "Receiver sampling policy and lifetime PER beta schedule."))
            report = TransferReport(
                source.provenance,
                source.identity,
                staged.target,
                staged.heads,
                staged.parameters,
                parameter_policy,
                state_policy,
                tuple(state),
            )
            _logger.info("Transfer plan before installation: %s", describe_changes(report.meaning_changes, full="the transfer report"))
            self._require_compiled_reward_transform()
            if fresh:
                epoch, retired = self.exploration.fresh_learning_for_transfer(boundary=boundary)
            else:
                boundary.begin_population_publication(owner=self)
            boundary.validate(role="population", owner=self)
            with process_rng_domain().device_invocation(
                participant=self._native_participant, operation_kind="install", lineage=None, cuda_devices=devices
            ):
                if fresh:
                    self.replay_buffer.clear()
                    self._flat_per_installation = self._flat_per_storage_identity(self.replay_buffer)
                    self._last_readiness = None
                    self._clock_ledger = self._clock_ledger.advance(predictor_dropped_rows=retired)
                    self.optimizer.state, self.optimizer.param_groups = optimizer.state, groups
                    if self.scheduler is not None:
                        assert scheduler_state is not None
                        self.scheduler.load_state_dict(scheduler_state)
                    self._optimizer_parameter_updates = counts
                    self._learner.reward_scale = RewardScale.initial(self._learner.reward_transform, updates=0)
                    self._optimizer_update_origin = {"lifetime_updates": self.clock_ledger.optimizer_updates, "curiosity_epoch": epoch}
                    self.training_step_counter = self.last_training_step = 0
                    self.last_td_error = 0.0
                    self._episode_telemetry = EMPTY_EPISODE_TELEMETRY
                    self._last_learner_batch = None
                    self.rollout_hidden, self.current_episodes = hidden, episodes
                    self.last_selected_q_values = None
                with torch.no_grad():
                    for receiving, value in copies:
                        receiving.copy_(value)
                    for parameter in self.q_network.parameters():
                        parameter.grad = None
                self.target_network.eval()
                self._checkpoint_revision += 1
            return report
        finally:
            self._step_active = False
