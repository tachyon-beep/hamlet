"""What one actor's decision looked like: its entry inputs, its choice, what that led to and the successor.

Training and policy play both describe a decision with this record, so a viewer can show either without
knowing which one it came from. The record holds everything an operator may see. What a participant may
see is decided later, by ``townlet.demo.viewer_frames``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from typing import Any, TypedDict, cast

import torch

from townlet.environment.interaction import InteractionBatch, interaction_record
from townlet.environment.reward_ledger import RunningTotal, derive_composition, reward_inputs_for_lane
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.recording.data_structures import RecordedEffect, RecordedInteraction
from townlet.substrate.base import SpatialSubstrate
from townlet.universe.compilers.terminals import EventBatch, EventRecord, event_record

#: The delivered reward's parts, in ledger order.
REWARD_CONTRIBUTORS = ("extrinsic", "intrinsic", "shaping", "adjustment")
REWARD_COMPONENTS = (*REWARD_CONTRIBUTORS, "composition")


class OfferCounts(TypedDict):
    """One deployed offer's counts since the episode began.

    An offer is occupied when the decision leaves the actor in its place, and an arrival is an occupied tick
    that began elsewhere. Both are ``None`` where the world has no places. ``arrivals`` is also ``None`` where
    nothing tells whether one of those ticks began elsewhere.
    """

    name: str
    occupied_ticks: int | None
    arrivals: int | None
    interaction_ticks: int
    interruptions: int
    completions: int


class OfferReading(OfferCounts):
    """The counts up to this decision, and whether the offer was available on entry."""

    available: bool


class EntryReading(TypedDict):
    """What the policy had when it chose."""

    observation: list[float]
    action_masks: list[bool]
    q_values: list[float]
    epsilon: float
    #: Learner updates behind the scores. The update that follows this decision is not included.
    optimizer_updates: int
    time_of_day: int | None
    #: Where the actor stood when it chose. Empty in a world without places.
    position: list[int | float]


class SuccessorReading(TypedDict):
    observation: list[float]
    action_masks: list[bool]


class DecisionRecord(TypedDict):
    tick: int
    entry: EntryReading
    action: int
    #: Offers that were in reach and available but whose requirement failed, in the order they were tried.
    refused_offers: list[str]
    interaction: RecordedInteraction
    events: EventRecord
    reward: float
    components: dict[str, float]
    reward_inputs: dict[str, Any]
    #: The episode's delivered payment up to and including this decision.
    episode_reward: float
    successor: SuccessorReading
    position: list[int | float]
    state: list[float]
    interaction_progress: float | None
    active_effects: list[RecordedEffect]
    offers: list[OfferReading]
    layout: dict[str, list[int | float]]
    done: bool


def host_copy(tensors: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Copy small tensors to the host with one transfer per device. ``float64`` holds every value exactly."""
    by_device: dict[torch.device, list[str]] = defaultdict(list)
    for name, tensor in tensors.items():
        by_device[tensor.device].append(name)
    copied = {}
    for names in by_device.values():
        flat = torch.cat([tensors[name].detach().reshape(-1).to(torch.float64) for name in names]).cpu()
        for name, part in zip(names, flat.split([tensors[name].numel() for name in names]), strict=True):
            copied[name] = part.reshape(tensors[name].shape).to(tensors[name].dtype)
    return copied


def occupied_offers(substrate: SpatialSubstrate, positions: torch.Tensor, places: Mapping[str, torch.Tensor]) -> list[frozenset[str]]:
    """The offers whose place holds each of these positions. A world without places has none.

    ``positions`` has one row per position, and each of ``places`` a single row.
    """
    if substrate.position_dim == 0:
        return [frozenset()] * len(positions)
    here = {name: substrate.is_on_position(positions, place).tolist() for name, place in places.items()}
    return [frozenset(name for name, inside in here.items() if inside[row]) for row in range(len(positions))]


class OfferTally:
    """Counts one world's decisions for each offer. Live decisions and recorded ones are counted here alike."""

    def __init__(self, names: Sequence[str], *, placed: bool) -> None:
        start: int | None = None
        if placed:
            start = 0
        self._rows: dict[str, OfferCounts] = {
            name: {
                "name": name,
                "occupied_ticks": start,
                "arrivals": start,
                "interaction_ticks": 0,
                "interruptions": 0,
                "completions": 0,
            }
            for name in names
        }

    def count(self, facts: RecordedInteraction, *, before: Collection[str] | None, after: Collection[str]) -> None:
        """Add one decision that led from the offers ``before`` to the offers ``after``.

        ``before`` is ``None`` when nothing tells where the decision began. Whether it arrived at an offer in
        ``after`` is then unknown, and so is that offer's number of arrivals from here on.
        """
        for name in after:
            self._add(name, "occupied_ticks")
            if before is None:
                self._rows[name] = {**self._rows[name], "arrivals": None}
            elif name not in before:
                self._add(name, "arrivals")
        if facts["resolved"] is not None:
            self._add(facts["resolved"], "interaction_ticks")
            if facts["completed"]:
                self._add(facts["resolved"], "completions")
        if facts["interrupted"] is not None:
            self._add(facts["interrupted"], "interruptions")

    def _add(self, name: str, count: str) -> None:
        # A new row each time, so that the rows handed out before stay as they were.
        row = self._rows[name]
        value = row[count]  # type: ignore[literal-required]
        if value is not None:
            self._rows[name] = cast(OfferCounts, {**row, count: value + 1})

    def rows(self) -> tuple[OfferCounts, ...]:
        """The counts so far. Later decisions do not change them."""
        return tuple(self._rows.values())


class DecisionCapture:
    """Read one world's decisions out of a batch, in the order ``begin``, then ``enter`` and ``leave`` per tick.

    Every read is a slice of what the step computed anyway. Nothing here draws, writes to the world or
    changes the batch.
    """

    def __init__(self, env: VectorizedHamletEnv, lane: int) -> None:
        self.env = env
        self.lane = lane
        self._row = slice(lane, lane + 1)
        self._names = tuple(sorted(env.affordance_slots, key=env.affordance_slots.__getitem__))
        self._placed = env.substrate.position_dim > 0
        self._multi_tick = env.vtc_interaction_progress_program.has_multi_tick_affordances()
        self._entry: dict[str, torch.Tensor] | None = None
        self._refusals: list[tuple[str, torch.Tensor]] = []

    def begin(self) -> None:
        """Start an episode once its layout and starting position are installed."""
        self._layout = host_copy({name: self.env.affordance_layout[name][self._row] for name in self._names})
        self._tally = OfferTally(self._names, placed=self._placed)
        self._episode_reward = RunningTotal(())
        self._entry = None
        self.done = False

    def enter(self, *, observations: torch.Tensor, epsilon: torch.Tensor, optimizer_updates: int) -> None:
        """Keep the entry readings that the step replaces. They stay on the device until ``leave``."""
        env, row = self.env, self._row
        self._refusals = []
        self._optimizer_updates = optimizer_updates
        self._entry_hour: int | None = None
        if env.enable_temporal_mechanics:
            self._entry_hour = env.time_of_day
        self._entry = {
            "observation": observations[row].clone(),
            "position": env.positions[row].clone(),
            "epsilon": epsilon[row].clone(),
            **{f"available.{name}": env._affordance_open_mask(name)[row].clone() for name in self._names},
        }

    def refuse(self, name: str, resolving: torch.Tensor, held: torch.Tensor) -> None:
        """Note an offer whose requirement was tested on this tick (the environment's ``requirement_observer``)."""
        self._refusals.append((name, (resolving & ~held)[self._row].clone()))

    def leave(
        self,
        *,
        actions: torch.Tensor,
        q_values: torch.Tensor | list[float],
        rewards: torch.Tensor,
        observations: torch.Tensor,
        dones: torch.Tensor,
        info: Mapping[str, Any],
    ) -> DecisionRecord:
        """Describe the decision that the step just resolved."""
        entry, self._entry = self._entry, None
        if entry is None:
            raise RuntimeError("A decision needs its entry readings first")
        env, row = self.env, self._row
        events, interaction = cast(EventBatch, info["events"]), cast(InteractionBatch, info["interaction"])
        components, terms = info["reward_components"], info["reward_terms"]
        # Everything this world contributes to the record leaves the device together.
        tensors = {
            **{f"entry.{name}": value for name, value in entry.items()},
            **{f"refused.{index}": refused for index, (_, refused) in enumerate(self._refusals)},
            **{f"events.{name}": events[name][row] for name in ("winner", "fired_all")},  # type: ignore[literal-required]
            **{
                f"interaction.{name}": interaction[name][row]  # type: ignore[literal-required]
                for name in ("active", "resolved_slot", "completed_slot", "interrupted_slot", "elapsed_ticks")
            },
            **{f"components.{name}": value[row] for name, value in components.items() if isinstance(value, torch.Tensor)},
            **{f"terms.{name}": terms[name][:, row] for name in ("fired", "values", "weights", "terms")},
            "intrinsic_weight": info["intrinsic_weight"][row],
            "entry_masks": info["entry_action_masks"][row],
            "successor_masks": info["successor_action_masks"][row],
            "action": actions[row],
            "reward": rewards[row],
            "successor": observations[row],
            "done": dones[row],
            "position": env.positions[row],
            "state": env.vfs_registry.agent_state()[row],
            "progress": env.interaction_progress[row],
        }
        if isinstance(q_values, torch.Tensor):
            tensors["q_values"] = q_values
        host = host_copy(tensors)

        def lane_of(prefix: str) -> dict[str, torch.Tensor]:
            return {name.removeprefix(prefix): value for name, value in host.items() if name.startswith(prefix)}

        world = (interaction["world_ids"][self.lane],)
        facts = interaction_record(cast(InteractionBatch, {**interaction, "world_ids": world, **lane_of("interaction.")}), 0)
        delivered = float(host["reward"][0])
        ledger = {name: float(host[f"components.{name}"][0]) for name in REWARD_CONTRIBUTORS}
        ledger["composition"] = derive_composition(delivered, *(ledger[name] for name in REWARD_CONTRIBUTORS))
        inputs = {
            "reward_terms": lane_of("terms."),
            "reward_components": lane_of("components."),
            "intrinsic_weight": host["intrinsic_weight"],
        }
        episode_reward = self._episode_reward.plus(delivered)
        self.done = bool(host["done"][0])
        positions = torch.cat((host["entry.position"], host["position"]))
        before, after = occupied_offers(env.substrate, positions, self._layout)
        self._tally.count(facts, before=before, after=after)
        record: DecisionRecord = {
            "tick": interaction["entry_tick"],
            "entry": {
                "observation": host["entry.observation"][0].tolist(),
                "action_masks": host["entry_masks"][0].tolist(),
                "q_values": host["q_values"].tolist() if isinstance(q_values, torch.Tensor) else list(q_values),
                "epsilon": float(host["entry.epsilon"][0]),
                "optimizer_updates": self._optimizer_updates,
                "time_of_day": self._entry_hour,
                "position": host["entry.position"][0].tolist(),
            },
            "action": int(host["action"][0]),
            "refused_offers": [name for index, (name, _) in enumerate(self._refusals) if bool(host[f"refused.{index}"][0])],
            "interaction": facts,
            "events": event_record(
                cast(
                    EventBatch, {**events, "world_ids": world, "episode_seqs": (events["episode_seqs"][self.lane],), **lane_of("events.")}
                ),
                0,
            ),
            "reward": delivered,
            "components": ledger,
            "reward_inputs": reward_inputs_for_lane(inputs, env.level.reward_program, 0),
            "episode_reward": episode_reward.value,
            "successor": {"observation": host["successor"][0].tolist(), "action_masks": host["successor_masks"][0].tolist()},
            "position": host["position"][0].tolist(),
            "state": host["state"][0].tolist(),
            "interaction_progress": self._progress(int(host["progress"][0])) if self._multi_tick else None,
            "active_effects": list(env.effect_records_for_lane(self.lane)),
            "offers": [{**counts, "available": bool(host[f"entry.available.{counts['name']}"][0])} for counts in self._tally.rows()],
            "layout": (
                {name: position[0].tolist() for name, position in self._layout.items()}
                if self._placed
                else {name: [] for name in self._names}
            ),
            "done": self.done,
        }
        # Only now. ``miss`` accounts for a decision that could not be described.
        self._episode_reward = episode_reward
        return record

    def miss(self, *, reward: float, done: bool) -> None:
        """Account for a decision that could not be described, so that later totals stay right."""
        self._episode_reward = self._episode_reward.plus(reward)
        self.done = done

    def _progress(self, ticks: int) -> float:
        offer = self.env.last_interaction_affordance[self.lane]
        if ticks <= 0 or offer is None:
            return 0.0
        duration = self.env.affordance_engine.get_duration_ticks(offer)
        return ticks / duration if duration > 0 else 0.0
