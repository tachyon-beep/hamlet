"""A resolved viewer policy, its session-owned decision stream and serving curiosity."""

import random
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from types import MappingProxyType
from typing import Any

import numpy as np
import torch

from townlet.config.evaluation_config import EvaluationConfig
from townlet.config.exploration_policy import IntrinsicTransitionContext, ResolvedExplorationPolicy
from townlet.config.world_roster import canonical_hash
from townlet.exploration import curiosity_checkpoint as codec
from townlet.exploration.provider_factory import make_backend
from townlet.exploration.world_curiosity_state import (
    OwnedWorldBackend,
    ServiceClock,
    SharedWorldBackend,
    WorldCuriosityDescriptor,
    WorldRandomSources,
    WorldRNGState,
    derive_world_seed,
)

# Each viewer session selects its curiosity sources from the recorded training worlds.
SOURCE_WORLD_IDS = "curiosity_source_world_ids"


@dataclass(frozen=True, slots=True)
class EvaluationRunView:
    policy_identity: str
    evaluation_hash: str
    evaluation_identity: str
    seed: int
    world_identity: str
    episode_cap: int
    epsilon: float
    policy_mode: str
    reward_metric: str
    curiosity_initialization: str
    curiosity_update_policy: str
    curiosity_source_world_ids: tuple[str, ...] | None
    overrides: Mapping[str, object]

    def to_dict(self) -> dict[str, Any]:
        sources = None
        if self.curiosity_source_world_ids is not None:
            sources = list(self.curiosity_source_world_ids)
        return {
            "policy_identity": self.policy_identity,
            "evaluation_hash": self.evaluation_hash,
            "evaluation_identity": self.evaluation_identity,
            "seed": self.seed,
            "world_identity": self.world_identity,
            "episode_cap": self.episode_cap,
            "epsilon": self.epsilon,
            "policy_mode": self.policy_mode,
            "reward_metric": self.reward_metric,
            "curiosity_initialization": self.curiosity_initialization,
            "curiosity_update_policy": self.curiosity_update_policy,
            "curiosity_source_world_ids": sources,
            "overrides": dict(self.overrides),
        }


def resolve_evaluation_view(
    evaluation: EvaluationConfig,
    *,
    evaluation_hash: str,
    policy_identity: str,
    exploration_policy: ResolvedExplorationPolicy,
    time_limit: int,
    overrides: Mapping[str, object],
    world_identity: str,
) -> EvaluationRunView:
    """Select the declared evaluation protocol and validate session overrides."""
    fields = evaluation.model_dump()
    unknown = overrides.keys() - ((fields.keys() - {"baselines"}) | {"episode_cap", SOURCE_WORLD_IDS})
    if unknown:
        raise ValueError(f"Unknown viewer overrides: {sorted(unknown)}")
    fields.update({name: value for name, value in overrides.items() if name in fields})
    resolved = EvaluationConfig.model_validate(fields)
    episode_cap = overrides.get("episode_cap", time_limit)
    if type(episode_cap) is not int or episode_cap < 1:
        raise ValueError("Viewer episode_cap must be a positive integer")
    sources: tuple[str, ...] | None = None
    selected = overrides.get(SOURCE_WORLD_IDS)
    if resolved.curiosity_initialization == "source_snapshot" and exploration_policy.curiosity_scope == "per_world":
        if not isinstance(selected, (list, tuple)) or not selected or any(type(world) is not str or not world for world in selected):
            raise ValueError(
                "per_world source_snapshot serving requires explicit curiosity_source_world_ids, one per viewer world: "
                "use --curiosity-source-world-ids for evaluation, --viewer-curiosity-source-world-ids for the viewer, or fresh curiosity"
            )
        sources = tuple(selected)
    elif selected is not None:
        raise ValueError("curiosity_source_world_ids selects per_world source_snapshot state only")
    identity = canonical_hash(
        {
            "schema": "evaluation-view-v1",
            "evaluation": resolved.model_dump(mode="json"),
            "episode_cap": episode_cap,
            SOURCE_WORLD_IDS: sources,
        }
    )
    return EvaluationRunView(
        policy_identity,
        evaluation_hash,
        identity,
        resolved.seed,
        world_identity,
        episode_cap,
        resolved.epsilon,
        resolved.policy_mode,
        resolved.reward_metric,
        resolved.curiosity_initialization,
        resolved.curiosity_update_policy,
        sources,
        MappingProxyType(dict(overrides)),
    )


def configure_policy(network: torch.nn.Module, mode: str) -> None:
    network.eval()
    if mode == "mc_dropout":
        for module in network.modules():
            # Inter-layer LSTM dropout is an nn.Dropout too (StackedLSTM).
            if isinstance(module, torch.nn.Dropout):
                module.train(True)


class DecisionStream:
    """Own CPU and selected-device draws used by the synchronous selector."""

    def __init__(self, device: torch.device, seed: int):
        self.cpu = torch.Generator(device="cpu").manual_seed(seed)
        self.cuda: torch.Generator | None = None
        if device.type == "cuda":
            self.cuda = torch.Generator(device=device).manual_seed(seed)
        self.device = device
        self.decisions = 0

    @contextmanager
    def activate(self) -> Iterator[None]:
        with torch.random.fork_rng(devices=[] if self.cuda is None else [self.device]):
            torch.set_rng_state(self.cpu.get_state())
            if self.cuda is not None:
                torch.cuda.set_rng_state(self.cuda.get_state(), self.device)
            yield
            self.cpu.set_state(torch.get_rng_state())
            if self.cuda is not None:
                self.cuda.set_state(torch.cuda.get_rng_state(self.device))
            self.decisions += 1


def _private(operation: Callable[[Any], Any], backend: Any, _sources: WorldRandomSources) -> Any:
    """Adapt a backend operation to a private owner, whose service draws stay in its world stream."""
    return operation(backend)


def _load_private(load: Callable[[Any, Any], None], native: Any, backend: Any, _sources: WorldRandomSources) -> None:
    load(backend, native)


def _capture_stream(devices: tuple[int, ...]) -> dict[str, Any]:
    return {
        "torch": torch.get_rng_state(),
        "cuda": {index: torch.cuda.get_rng_state(index) for index in devices},
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }


def _install_stream(state: dict[str, Any]) -> None:
    torch.set_rng_state(state["torch"])
    for index, value in state["cuda"].items():
        torch.cuda.set_rng_state(value, index)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])


@contextmanager
def preserve_evaluation_rng() -> Iterator[None]:
    """Restore the caller's streams even after a failed checkpoint load or policy decision."""
    saved = _capture_stream(tuple(range(torch.cuda.device_count())) if torch.cuda.is_available() else ())
    try:
        yield
    finally:
        _install_stream(saved)


def _seeded_stream(seed: int, devices: tuple[int, ...]) -> dict[str, Any]:
    return {
        "torch": torch.Generator().manual_seed(seed).get_state(),
        "cuda": {index: torch.Generator(device=f"cuda:{index}").manual_seed(seed).get_state() for index in devices},
        "python": random.Random(seed).getstate(),
        "numpy": np.random.RandomState(seed % 2**32).get_state(),
    }


class ServingCuriosity:
    """Viewer-owned curiosity providers for one loaded model; never a training owner.

    per_world scope gives every evaluation world its own provider and RNG stream,
    derived from its evaluation ID; shared scope serves one provider. A
    ``source_snapshot`` clones learned native state out of the loaded publication:
    per_world selects explicit source world IDs, one independent copy per
    evaluation world; shared copies the one shared provider. Source pending work
    stays archived and is never trained into a copy; the publication is only read.

    Update policies: ``read_only`` scores without mutating any provider state;
    ``reward_statistics_only`` also updates novelty normalisation (and count
    tables); ``local_learning`` additionally admits each eligible row to its own
    provider's service queue, training the viewer's copy. Adaptive weight
    annealing is a training episode-completion effect and never runs here. A policy
    a family cannot honour is reported, not pretended: ``describe()`` names the
    effective behaviour (``none`` has no state; ICM has no reward statistics; a
    count table is the whole learned state, so every non-read-only policy updates it).

    The shared provider draws from its own stream seeded by the evaluation seed;
    process-global RNG state is never advanced. Every checkpoint (re)load rebuilds
    serving curiosity, discarding statistics and local learning accumulated in the
    previous session.
    """

    def __init__(
        self,
        *,
        policy: ResolvedExplorationPolicy,
        view: EvaluationRunView,
        world_ids: tuple[str, ...],
        observation_dim: int,
        action_dim: int,
        training_seed: int,
        device: torch.device,
        source_bank: Mapping[str, Any] | None,
    ) -> None:
        self.policy = ResolvedExplorationPolicy.from_dict(policy.to_dict())
        self.scope = self.policy.curiosity_scope
        self.world_ids = tuple(world_ids)
        self.initialization = view.curiosity_initialization
        if self.initialization == "fresh" and self.scope == "shared" and self.policy.predictor_cardinality is not None:
            self.policy = replace(self.policy, predictor_cardinality=len(self.world_ids))
        self.update_policy = view.curiosity_update_policy
        if self.update_policy not in ("reward_statistics_only", "read_only", "local_learning"):
            raise ValueError(f"unknown serving curiosity update policy {self.update_policy!r}")
        self.device = torch.device(device)
        devices: tuple[int, ...] = ()
        if self.device.type == "cuda":
            assert self.device.index is not None
            devices = (self.device.index,)
        descriptor = WorldCuriosityDescriptor.from_policy(
            self.policy,
            world_ids=self.world_ids,
            observation_dim=observation_dim,
            action_dim=action_dim,
            training_seed=view.seed if self.initialization == "fresh" else training_seed,
        )
        self.source_world_ids: tuple[str, ...] | None = None
        natives: dict[str | None, Any] = {}
        if self.policy.strategy != "none" and self.initialization == "source_snapshot":
            if source_bank is None:
                raise ValueError("source_snapshot serving requires the loaded publication's curiosity state")
            natives = codec.select_serving_sources(
                source_bank, policy=self.policy, world_ids=self.world_ids, source_world_ids=view.curiosity_source_world_ids
            )
            self.source_world_ids = view.curiosity_source_world_ids
        elif self.policy.strategy != "none" and self.initialization != "fresh":
            raise ValueError(f"unknown serving curiosity initialization {self.initialization!r}")

        def build(world: str | None, rng: WorldRNGState | None) -> Any:
            return make_backend(
                self.policy,
                world_id=world,
                obs_dim=observation_dim,
                action_dim=action_dim,
                device=self.device,
                rng=rng,
                descriptor=None if world is None else descriptor,
            )

        def load(backend: Any, native: Any) -> None:
            codec.validate_native(backend, native, policy=self.policy, descriptor=descriptor)
            backend.load_state(codec.owned(native))

        # Every provider is built off-side; a refusal leaves the previous session untouched.
        self._owners: dict[str | None, OwnedWorldBackend | SharedWorldBackend] = {}
        if self.scope == "per_world":
            for world in self.world_ids:
                rng = WorldRNGState.create(descriptor=descriptor, world_id=world, cuda_devices=devices)
                owner = OwnedWorldBackend.construct(rng=rng, factory=partial(build, world))
                if natives:
                    owner.call(partial(_load_private, load, natives[world]), lineage=None)
                self._owners[world] = owner
        else:
            self._stream = _seeded_stream(
                derive_world_seed(training_seed=view.seed, world_id="shared", provider_kind=self.policy.strategy, component="serving"),
                devices,
            )
            with self._shared_stream():
                shared = SharedWorldBackend.construct(factory=lambda: build(None, None), cuda_devices=devices)
                if natives:
                    shared.call(lambda backend: load(backend, natives[None]), lineage=None)
            self._owners[None] = shared
        self._positions: dict[str | None, int] = {}
        for key in self._owners:
            position = 0
            if self.policy.strategy in ("rnd", "adaptive_rnd", "icm"):
                _, clock, _ = codec.native_ledger(self.snapshot(key), self.policy.strategy)
                if clock["service_position"] is not None:
                    position = clock["service_position"]
            self._positions[key] = position

    @contextmanager
    def _shared_stream(self) -> Iterator[None]:
        """Run shared provider work on this session's own stream and restore the process streams."""
        saved = _capture_stream(tuple(self._stream["cuda"]))
        _install_stream(self._stream)
        try:
            yield
        finally:
            self._stream = _capture_stream(tuple(self._stream["cuda"]))
            _install_stream(saved)

    @property
    def effective_update(self) -> str:
        """What the selected update policy actually does to this family's provider state."""
        family = self.policy.strategy
        if family == "none":
            return "not_applicable"
        if self.update_policy == "read_only":
            return "read_only"
        if family == "count_based":
            return "count_table_updates"
        if family == "icm" and self.update_policy == "reward_statistics_only":
            return "read_only"
        if self.update_policy == "reward_statistics_only":
            return "reward_statistics_updates"
        return "local_learning"

    def describe(self) -> dict[str, Any]:
        """The actual serving semantics, for the viewer's episode record."""
        sources = None
        if self.source_world_ids is not None:
            sources = list(self.source_world_ids)
        return {
            "curiosity_scope": self.scope,
            "curiosity_initialization": self.initialization,
            "curiosity_update_policy": self.update_policy,
            "curiosity_effective_update": self.effective_update,
            "curiosity_source_world_ids": sources,
        }

    def snapshot(self, world_id: str | None) -> Any:
        """Owned native state of one evaluation world's provider (``None`` names the shared one)."""
        owner = self._owners[world_id]
        if isinstance(owner, OwnedWorldBackend):
            return owner.snapshot(lineage=None)["backend"]
        with self._shared_stream():
            return owner.snapshot(lineage=None)["backend"]

    def reward(
        self, *, predecessor: torch.Tensor, actions: torch.Tensor, successor: torch.Tensor, active: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score each active row with its own world's provider; return raw novelty and runtime scale."""
        family = self.policy.strategy
        rows = len(self.world_ids)
        if predecessor.shape[0] != rows or successor.shape != predecessor.shape or actions.shape != (rows,) or active.shape != (rows,):
            raise ValueError("serving curiosity rows must match the evaluation worlds")
        raw = torch.zeros(rows, device=successor.device, dtype=torch.float32)
        scales = torch.zeros_like(raw)
        indexes = active.nonzero().flatten().tolist()
        groups: list[tuple[str | None, list[int]]] = []
        if self.scope == "per_world":
            groups = [(self.world_ids[index], [index]) for index in indexes]
        elif indexes:
            groups = [(None, indexes)]
        update_stats = self.update_policy != "read_only"
        learn = self.update_policy == "local_learning" and family in ("rnd", "adaptive_rnd", "icm")
        for key, group in groups:
            # Private clocks count this world's own admissions; the shared clock counts vector ticks.
            position = self._positions[key] + (len(group) if self.scope == "per_world" else 1)
            context = IntrinsicTransitionContext(
                predecessor=predecessor[group],
                actions=actions[group],
                successor=successor[group],
                active_on_entry=torch.ones(len(group), dtype=torch.bool, device=successor.device),
                vector_tick=position,
            )

            score = partial(self._score, context=context, position=position, update_stats=update_stats, learn=learn)
            owner = self._owners[key]
            if isinstance(owner, OwnedWorldBackend):
                novelty, scale = owner.call(partial(_private, score), lineage=None)
            else:
                with self._shared_stream():
                    novelty, scale = owner.call(score, lineage=None)
            raw[group] = novelty.to(raw)
            scales[group] = scale
            if learn:
                self._positions[key] = position
        return raw, scales

    def _score(
        self, backend: Any, *, context: IntrinsicTransitionContext, position: int, update_stats: bool, learn: bool
    ) -> tuple[torch.Tensor, float]:
        family = self.policy.strategy
        if family == "icm":
            novelty = backend.compute_transition_novelty(context, update_stats=update_stats)
        else:
            novelty = backend.compute_intrinsic_rewards(context.successor, update_stats=update_stats)
        if family == "none":
            scale = 0.0
        elif family == "adaptive_rnd":
            scale = backend.get_intrinsic_weight()
        else:
            scale = self.policy.initial_intrinsic_weight
        if novelty.shape != (len(context.actions),) or not bool(torch.isfinite(novelty).all()):
            raise RuntimeError("serving curiosity provider returned invalid reward")
        if learn:
            # RND ingests the predecessor row; ICM learns from the whole transition.
            clock = ServiceClock(self.policy.service_clock_unit, position)
            if family == "icm":
                backend.admit_and_service_at(context, clock=clock)
            else:
                backend.admit_and_service_at(context.predecessor, clock=clock)
        return novelty, scale
