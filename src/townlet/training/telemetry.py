"""Per-batch-episode BAC telemetry: device accumulators read once, at publication.

Every value here is immutable. Recording returns a new value, so a reference taken at any
tick is a consistent snapshot without a copy: the runner keeps the reference on its episode
prefix and publishes exactly what the prefix saw, even when a later tick fails after the
population moved on.

Nothing here draws RNG, changes a module's mode, or synchronizes the device while
recording. :func:`episode_scalars` and :meth:`InteractionTelemetry.read` each perform one
batched device read per episode.
Nothing is persisted: a batch episode starts from :data:`EMPTY_EPISODE_TELEMETRY`, and
checkpoints are taken only at batch-episode boundaries.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

import torch

if TYPE_CHECKING:
    from townlet.environment.interaction import InteractionBatch

# One learner update's statistics, in this order (see DQNLearner.update).
LEARNER_UPDATE_FIELDS: tuple[str, ...] = (
    "loss",
    "td_abs_mean",
    "td_abs_max",
    "q_mean",
    "q_abs_max",
    "target_mean",
    "grad_norm",
    "clipped",
)
_EMPTY_READINGS: Mapping[str, int | float] = MappingProxyType({})
_EMPTY_TOKEN: Mapping[str, torch.Tensor] = MappingProxyType({})
_EMPTY_BACKEND_READINGS: Mapping[str, Mapping[str, float]] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class LearnerTelemetry:
    """Sums and maxima of every update's statistics vector, plus the last vector.

    ``fields`` names each position: :data:`LEARNER_UPDATE_FIELDS`, then the brain's
    per-group gradient norms, weight norms and stream statistics.
    """

    fields: tuple[str, ...] = ()
    updates: int = 0
    sums: torch.Tensor | None = None
    maxima: torch.Tensor | None = None
    last: torch.Tensor | None = None
    target_syncs: int = 0
    learning_rate: float | None = None

    def record(self, fields: tuple[str, ...], stats: torch.Tensor, *, target_synced: bool, learning_rate: float) -> LearnerTelemetry:
        if self.sums is None or self.maxima is None:
            sums, maxima = stats, stats
        else:
            if fields != self.fields:
                raise ValueError("Learner telemetry fields changed inside one batch episode")
            sums, maxima = self.sums + stats, torch.maximum(self.maxima, stats)
        return LearnerTelemetry(
            fields=fields,
            updates=self.updates + 1,
            sums=sums,
            maxima=maxima,
            last=stats,
            target_syncs=self.target_syncs + int(target_synced),
            learning_rate=learning_rate,
        )


@dataclass(frozen=True, slots=True)
class ReplayTelemetry:
    """The replay's state at the episode's last training tick (host values)."""

    readings: Mapping[str, int | float] = _EMPTY_READINGS
    # PER only, host numpy reductions over each sampled batch: the importance-weight mean and
    # minimum, and the mean draw probability relative to a uniform draw (1.0 = uniform).
    weight_sum: float = 0.0
    weight_min: float | None = None
    draw_ratio_sum: float = 0.0
    sampled_updates: int = 0


@dataclass(frozen=True, slots=True)
class CuriosityTelemetry:
    """Host sums from the predictor service receipts the population already holds.

    ``loss_sum`` covers ``loss_updates`` updates; ``inverse_loss_sum`` and ``forward_loss_sum``
    cover ``split_updates`` (ICM only). A service call answered from the bank's replay cache
    counts its updates in ``optimizer_updates`` but adds no loss: that loss was read before.
    """

    optimizer_updates: int = 0
    overflow_updates: int = 0
    loss_sum: float = 0.0
    loss_updates: int = 0
    inverse_loss_sum: float = 0.0
    forward_loss_sum: float = 0.0
    split_updates: int = 0
    # Each backend's last state readings (RND normalizer, adaptive gate, count table), keyed by
    # its world (per_world) or by the scope (shared); published as the mean over backends.
    readings: Mapping[str, Mapping[str, float]] = _EMPTY_BACKEND_READINGS


@dataclass(frozen=True, slots=True)
class HiddenResetTelemetry:
    """LSTM rollout memory norms recorded at each lane reset, before zeroing (device sum)."""

    resets: int = 0
    norm_sum: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class EpisodeTelemetry:
    learner: LearnerTelemetry = LearnerTelemetry()
    replay: ReplayTelemetry = ReplayTelemetry()
    curiosity: CuriosityTelemetry = CuriosityTelemetry()
    hidden: HiddenResetTelemetry = HiddenResetTelemetry()
    # Token-set diagnostics on the episode's last learner batch, taken at the batch commit.
    token: Mapping[str, torch.Tensor] = _EMPTY_TOKEN

    def with_learner(self, learner: LearnerTelemetry) -> EpisodeTelemetry:
        return replace(self, learner=learner)


EMPTY_EPISODE_TELEMETRY = EpisodeTelemetry()


@dataclass(frozen=True, slots=True)
class DriveTelemetry:
    """Per-term sums over one batch episode, accumulated by the runner from ``info``.

    ``term_sums`` is [T, N] float64 (lane sums of each term's paid contribution);
    ``fire_counts`` is [T, N] int64 (eligible lane-steps on which the term's ``when`` held);
    ``eligible`` is [N] int64 (eligible lane-steps); ``potential_sums`` is [P] float64 over
    eligible lane-steps. ``intrinsic_weight_sum`` and ``novelty_sum`` sum the authored
    intrinsic ``weight`` and the provider's raw novelty over eligible lane-steps.
    """

    term_ids: tuple[str, ...]
    term_ledgers: tuple[str, ...]
    term_kinds: tuple[str, ...]
    potential_ids: tuple[str, ...]
    curiosity: bool
    term_sums: torch.Tensor
    fire_counts: torch.Tensor
    eligible: torch.Tensor
    potential_sums: torch.Tensor
    intrinsic_weight_sum: torch.Tensor
    novelty_sum: torch.Tensor

    @classmethod
    def empty(
        cls,
        *,
        term_ids: tuple[str, ...],
        term_ledgers: tuple[str, ...],
        term_kinds: tuple[str, ...],
        potential_ids: tuple[str, ...],
        curiosity: bool,
        num_agents: int,
        device: torch.device,
    ) -> DriveTelemetry:
        return cls(
            term_ids=term_ids,
            term_ledgers=term_ledgers,
            term_kinds=term_kinds,
            potential_ids=potential_ids,
            curiosity=curiosity,
            term_sums=torch.zeros((len(term_ids), num_agents), dtype=torch.float64, device=device),
            fire_counts=torch.zeros((len(term_ids), num_agents), dtype=torch.int64, device=device),
            eligible=torch.zeros(num_agents, dtype=torch.int64, device=device),
            potential_sums=torch.zeros(len(potential_ids), dtype=torch.float64, device=device),
            intrinsic_weight_sum=torch.zeros((), dtype=torch.float64, device=device),
            novelty_sum=torch.zeros((), dtype=torch.float64, device=device),
        )

    def record(
        self,
        *,
        eligible: torch.Tensor,
        contributions: torch.Tensor,
        fired: torch.Tensor,
        potentials: torch.Tensor,
        intrinsic_weight: torch.Tensor,
        novelty: torch.Tensor,
    ) -> DriveTelemetry:
        """Add one tick. ``contributions``/``fired`` are [T, N]; ``potentials`` is [P, N]."""
        mask = eligible.to(torch.float64)
        novelty_sum = self.novelty_sum
        intrinsic_weight_sum = self.intrinsic_weight_sum
        if self.curiosity:
            novelty_sum = novelty_sum + (novelty.double() * mask).sum()
            intrinsic_weight_sum = intrinsic_weight_sum + (intrinsic_weight.double() * mask).sum()
        return replace(
            self,
            term_sums=self.term_sums + contributions.double() * mask,
            fire_counts=self.fire_counts + (fired & eligible).long(),
            eligible=self.eligible + eligible.long(),
            potential_sums=self.potential_sums + (potentials.double() * mask).sum(dim=1),
            intrinsic_weight_sum=intrinsic_weight_sum,
            novelty_sum=novelty_sum,
        )


class OfferCounts(NamedTuple):
    """What one world's decisions did to one offer over a batch episode."""

    effort_ticks: int
    interruptions: int
    completions: int


@dataclass(frozen=True, slots=True)
class InteractionTelemetry:
    """Each world's resolved, interrupted and completed decisions per deployed offer.

    ``counts`` is [3, N, S] int64 in :class:`OfferCounts` order. The three are independent facts of
    the resolved decision: a completion is never derived from effort and a duration, and one
    decision can interrupt one offer and complete another.
    """

    offers: tuple[str, ...]
    slots: torch.Tensor
    counts: torch.Tensor

    @classmethod
    def empty(cls, *, affordance_slots: Mapping[str, int], num_agents: int, device: torch.device) -> InteractionTelemetry:
        return cls(
            offers=tuple(affordance_slots),
            slots=torch.tensor(tuple(affordance_slots.values()), dtype=torch.long, device=device),
            counts=torch.zeros((len(OfferCounts._fields), num_agents, len(affordance_slots)), dtype=torch.int64, device=device),
        )

    def record(self, batch: InteractionBatch) -> InteractionTelemetry:
        """Add one decision per world. A world inactive on entry adds nothing."""
        facts = torch.stack((batch["resolved_slot"], batch["interrupted_slot"], batch["completed_slot"]))
        return replace(self, counts=self.counts + ((facts.unsqueeze(-1) == self.slots) & batch["active"].unsqueeze(-1)))

    def read(self) -> tuple[dict[str, OfferCounts], ...]:
        """One device read: each world's counts for every offer its decisions touched."""
        lanes = self.counts.permute(1, 2, 0).cpu().tolist()
        return tuple({name: OfferCounts(*counts) for name, counts in zip(self.offers, lane, strict=True) if any(counts)} for lane in lanes)


def _read(tensors: list[torch.Tensor]) -> list[float]:
    """One device read for every tensor (each flattened, float64)."""
    if not tensors:
        return []
    return torch.cat([tensor.detach().reshape(-1).to(torch.float64) for tensor in tensors]).cpu().tolist()


@dataclass(frozen=True, slots=True)
class EpisodeScalars:
    """The scalars one batch episode publishes, grouped by TensorBoard step axis."""

    by_update_clock: dict[str, int | float]
    by_predictor_clock: dict[str, int | float]
    by_episode: dict[str, int | float]


def episode_scalars(
    telemetry: EpisodeTelemetry,
    drive: DriveTelemetry | None,
    *,
    participating_lanes: torch.Tensor,
) -> EpisodeScalars:
    """Read every accumulator in one device transfer and name each scalar.

    ``participating_lanes`` is a bool [N] host tensor: drive sums are averaged over the lanes
    that took at least one eligible step.
    """
    learner, replay, curiosity, hidden = telemetry.learner, telemetry.replay, telemetry.curiosity, telemetry.hidden
    tensors: list[torch.Tensor] = []
    if learner.sums is not None:
        assert learner.maxima is not None and learner.last is not None
        tensors += [learner.sums, learner.maxima, learner.last]
    token_names = tuple(telemetry.token)
    tensors += [telemetry.token[name] for name in token_names]
    if hidden.norm_sum is not None:
        tensors.append(hidden.norm_sum)
    if drive is not None:
        tensors += [drive.term_sums, drive.fire_counts, drive.eligible, drive.potential_sums, drive.intrinsic_weight_sum, drive.novelty_sum]
    values = iter(_read(tensors))

    def take(count: int) -> list[float]:
        return [next(values) for _ in range(count)]

    by_update: dict[str, int | float] = {}
    if learner.sums is not None:
        width = len(learner.fields)
        sums, maxima, last = take(width), take(width), take(width)
        stats = {name: (total, peak, final) for name, total, peak, final in zip(learner.fields, sums, maxima, last, strict=True)}
        updates = learner.updates
        by_update["Learner/Updates_Count"] = updates
        by_update["Learner/Loss_Mean"] = stats["loss"][0] / updates
        by_update["Learner/TD_Abs_Mean"] = stats["td_abs_mean"][0] / updates
        by_update["Learner/TD_Abs_Max"] = stats["td_abs_max"][1]
        by_update["Learner/Q_Mean"] = stats["q_mean"][0] / updates
        by_update["Learner/Q_Abs_Max"] = stats["q_abs_max"][1]
        by_update["Learner/Target_Mean"] = stats["target_mean"][0] / updates
        by_update["Learner/Grad_Norm_Mean"] = stats["grad_norm"][0] / updates
        by_update["Learner/Grad_Norm_Max"] = stats["grad_norm"][1]
        by_update["Learner/Clip_Frac"] = stats["clipped"][0] / updates
        assert learner.learning_rate is not None
        by_update["Learner/Learning_Rate"] = learner.learning_rate
        by_update["Learner/Target_Syncs_Count"] = learner.target_syncs
        for name, (total, _peak, final) in stats.items():
            if name.startswith("grad_norm/"):
                by_update[f"Brain/Grad_Norm/{name.removeprefix('grad_norm/')}_Mean"] = total / updates
            elif name.startswith("weight_norm/"):
                by_update[f"Brain/Weight_Norm/{name.removeprefix('weight_norm/')}"] = final
            elif name.startswith("stream/"):
                by_update[f"Brain/Dueling/{name.removeprefix('stream/')}_Mean"] = total / updates
    token_values = take(len(token_names))
    if learner.sums is not None:
        for name, value in zip(token_names, token_values, strict=True):
            by_update[f"Brain/Token/{name}"] = value
    hidden_norm: float | None = None
    if hidden.norm_sum is not None:
        (norm_sum,) = take(1)
        if hidden.resets:
            hidden_norm = norm_sum / hidden.resets

    by_predictor: dict[str, int | float] = {}
    if curiosity.optimizer_updates:
        by_predictor["Curiosity/Predictor_Updates_Count"] = curiosity.optimizer_updates
        by_predictor["Curiosity/Predictor_Overflow_Count"] = curiosity.overflow_updates
    if curiosity.loss_updates:
        by_predictor["Curiosity/Predictor_Loss_Mean"] = curiosity.loss_sum / curiosity.loss_updates
    if curiosity.split_updates:
        by_predictor["Curiosity/ICM/Inverse_Loss_Mean"] = curiosity.inverse_loss_sum / curiosity.split_updates
        by_predictor["Curiosity/ICM/Forward_Loss_Mean"] = curiosity.forward_loss_sum / curiosity.split_updates

    by_episode: dict[str, int | float] = {}
    names = sorted({name for readings in curiosity.readings.values() for name in readings})
    for name in names:
        reported = [readings[name] for readings in curiosity.readings.values() if name in readings]
        by_episode[f"Curiosity/{name}"] = sum(reported) / len(reported)
    if hidden_norm is not None:
        by_episode["Brain/LSTM/Hidden_Norm_At_Reset_Mean"] = hidden_norm
    for name, value in replay.readings.items():
        by_episode[f"Replay/{name}"] = value
    if replay.sampled_updates:
        by_episode["Replay/Weight_Mean"] = replay.weight_sum / replay.sampled_updates
        assert replay.weight_min is not None
        by_episode["Replay/Weight_Min"] = replay.weight_min
        by_episode["Replay/Sampled_Draw_Ratio_Mean"] = replay.draw_ratio_sum / replay.sampled_updates
    if drive is not None:
        terms, lanes = drive.term_sums.shape
        term_sums = take(terms * lanes)
        fire_counts = take(terms * lanes)
        eligible = take(lanes)
        potentials = take(len(drive.potential_ids))
        (weight_sum,) = take(1)
        (novelty_sum,) = take(1)
        participating = [lane for lane in range(lanes) if bool(participating_lanes[lane]) and eligible[lane] > 0]
        eligible_steps = sum(eligible[lane] for lane in participating)
        for index, (term_id, ledger, kind) in enumerate(zip(drive.term_ids, drive.term_ledgers, drive.term_kinds, strict=True)):
            row = slice(index * lanes, (index + 1) * lanes)
            sums, fires = term_sums[row], fire_counts[row]
            if participating:
                by_episode[f"Drive/{ledger.capitalize()}/{term_id}"] = sum(sums[lane] for lane in participating) / len(participating)
                if kind == "terminal":
                    by_episode[f"Drive/Fire_Rate/{term_id}"] = sum(1 for lane in participating if fires[lane] > 0) / len(participating)
                elif kind == "step":
                    by_episode[f"Drive/Fire_Rate/{term_id}"] = sum(fires[lane] for lane in participating) / eligible_steps
        if eligible_steps:
            for potential_id, total in zip(drive.potential_ids, potentials, strict=True):
                by_episode[f"Drive/Potential/{potential_id}_Mean"] = total / eligible_steps
            if drive.curiosity:
                by_episode["Drive/Intrinsic/Weight_Mean"] = weight_sum / eligible_steps
                by_episode["Curiosity/Novelty_Mean"] = novelty_sum / eligible_steps
    if next(values, None) is not None:
        raise AssertionError("Telemetry read left values unconsumed")
    return EpisodeScalars(by_update, by_predictor, by_episode)
