"""Viewer protocol 7.0.0: what the server says, and what each audience may read.

``ViewedLevel`` turns a decision into the operator's message, whichever source it came from. The operator sees
everything. ``ParticipantView`` rebuilds each message from the fields a participant may have: what the agent
itself observes, its legality, choice, payment and public results. It copies allowed fields and never removes
forbidden ones, so a new field or message stays withheld until someone allows it here.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import Any, Literal, NamedTuple, get_args

from townlet.demo.attempts import AttemptStatus
from townlet.demo.decision_record import REWARD_COMPONENTS, DecisionRecord, OfferCounts, OfferReading
from townlet.demo.presentation import build_bar_roster, presentation_payload
from townlet.substrate.description import SubstrateDescription
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.dto.token_spec import TokenSpec, identity_keys
from townlet.universe.inspection import possible_writers
from townlet.vfs.schema import VariableScope

VIEWER_PROTOCOL = "7.0.0"

View = Literal["operator", "participant"]
VIEWS: tuple[View, ...] = get_args(View)
SourceKind = Literal["training", "checkpoint", "fresh_policy", "recording"]
DecisionStatus = Literal["observed", "accepted", "retained", "withdrawn"]
Message = dict[str, Any]


def decision_status(status: AttemptStatus) -> DecisionStatus:
    """The protocol calls the decisions of an open attempt observed."""
    return "observed" if status == "open" else status


def totals_by_standing(status: DecisionStatus, reward: float) -> dict[str, float]:
    """The episode's delivered payment, in the one total its standing allows. Withdrawn payment is in none."""
    return {name: reward if status == counted else 0.0 for name, counted in _TOTALS.items()}


_TOTALS: dict[str, DecisionStatus] = {"provisional": "observed", "accepted": "accepted", "retained": "retained"}


#: An entity that the agent learns of only by observing it: the token type of its own rows, and its name.
Entity = tuple[str, str]


class ObservedValue(NamedTuple):
    """What one compact observation value is, from the compiled layout."""

    #: ``type[binding].feature``.
    name: str
    #: The same with the slot's number for the binding. The layout alone tells that much.
    unnamed: str
    #: The entity that ``name`` gives away, or ``None`` if it tells nothing the agent has to observe first.
    reveals: Entity | None
    #: Whether a nonzero value means that the row's entity is observed.
    presence: bool


def observed_values(spec: TokenSpec) -> tuple[ObservedValue, ...]:
    layout, keys = spec.compact_layout(), identity_keys(spec)
    values: list[ObservedValue] = []
    for token_type in spec.types:
        kind = token_type.type_name
        features = layout.get_type(kind)
        assert features is not None
        for index, binding in enumerate(token_type.slot_bindings):
            subject: object = binding.filler_ref
            reveals: Entity | None = None
            if binding.filler_kind != "static":
                # A dynamic slot is bound to a filler at runtime, so only its number is a fact of the layout.
                subject = binding.slot_index
            elif kind in ("affordance", "structure"):
                reveals = kind, binding.filler_ref
            elif binding.scope in (VariableScope.AFFORDANCE, VariableScope.ITEM):
                # The variable belongs to one offer, or to one kind of item.
                reveals = binding.scope.value, keys[kind][index].owner
            values.extend(
                ObservedValue(f"{kind}[{subject}].{feature}", f"{kind}[{binding.slot_index}].{feature}", reveals, feature == "presence")
                for feature in features.dynamic_features
            )
    return tuple(values)


class ViewedLevel:
    """One served level's declarations, and the operator's messages about it."""

    def __init__(self, compiled: CompiledUniverse, level_name: str, substrate: SubstrateDescription, *, action_names: Mapping[int, str]):
        level = compiled.get_level(level_name)
        self.level_name = level_name
        self.substrate = substrate
        self.action_names = action_names
        self.observed_values = observed_values(level.token_spec)
        self._practice = level.practice_program
        self.meters = build_bar_roster(compiled, level_name)
        self.presentation = presentation_payload(compiled.presentation)
        #: How the pack shows each offer it says that about.
        self.shown_offers: dict[str, Any] = {}
        if self.presentation is not None:
            self.shown_offers = self.presentation["affordances"]
        #: What the level's declarations could change. A listed writer may never have fired.
        self.dependencies = possible_writers(compiled, level_name)
        deployed = set(level.settings.enabled_affordances)
        #: The authored requirement of each deployed offer, ``None`` where it has none.
        self.requirements = {entry.name: entry.requires for entry in level.affordances.affordances if entry.name in deployed}
        self.exposed = frozenset(variable.id for variable in level.vfs_variables if "agent" in variable.exposed_to)
        published = {token_type.type_name for token_type in level.token_spec.types if token_type.capacity}
        everywhere = level.settings.active_vision == "global"
        #: Whether the agent observes every offer, or every wall, wherever it stands.
        self.offers_observed = everywhere and "affordance" in published
        self.walls_observed = everywhere and "structure" in published
        #: Why no offer can be occupied, if none can.
        self._no_places: str | None = None
        if substrate["rank"] == 0:
            self._no_places = "This world has no places."

    def offers(self, layout: Mapping[str, Sequence[int | float]] | None) -> list[Message]:
        """Every deployed offer with its place in this episode, or ``None`` before the episode or without places."""
        return [
            {
                "name": name,
                "label": self.shown_offers[name]["label"] if name in self.shown_offers else name,
                "coordinates": list(layout[name]) if layout and layout.get(name) else None,
            }
            for name in self.requirements
        ]

    def named(self, observation: Sequence[float] | None) -> list[Message] | None:
        if observation is None:
            return None
        return [{"name": observed.name, "value": value} for observed, value in zip(self.observed_values, observation, strict=True)]

    def offer_rows(self, readings: Iterable[OfferReading | OfferCounts]) -> list[Message]:
        """Each offer's readings, with the reason why its ``occupied_ticks`` or ``arrivals`` is ``None``."""
        rows = []
        for reading in readings:
            uncounted = self._no_places
            if uncounted is None and reading["arrivals"] is None:
                uncounted = "The recording does not hold where the episode began, so its first decision may not have arrived here."
            rows.append({"available": None, **reading, "uncounted": uncounted})
        return rows

    def meter_values(self, state: Sequence[float]) -> dict[str, float]:
        """Each drawn variable's value, from the agent state roster."""
        return {row["name"]: float(state[row["index"]]) for row in self.meters}

    def icon(self, offer: str) -> str | None:
        """The declared icon, or ``None``. No offer gets one from its name."""
        return self.shown_offers[offer]["icon"] if offer in self.shown_offers else None

    def grid(self, position: Sequence[int | float], layout: Mapping[str, Sequence[int | float]], last_action: int) -> Message | None:
        """The map of a rank-two grid. No other space has one."""
        if self.substrate["kind"] != "grid" or self.substrate["rank"] != 2:
            return None
        width, height = self.substrate["sizes"]
        return {
            "width": width,
            "height": height,
            "blocked": self.substrate["blocked"],
            "agents": [{"id": "agent_0", "x": position[0], "y": position[1], "color": "#4CAF50", "last_action": last_action}],
            "affordances": [{"type": name, "icon": self.icon(name), "x": place[0], "y": place[1]} for name, place in layout.items()],
        }

    def resolution(self, action: int, resolved: str | None, refused: Sequence[str] | None) -> Message:
        """What was attempted, what resolved it and the open offers that refused it first. ``None``: not recorded."""
        name = self.action_names.get(action)
        return {
            "attempted": name if name == "INTERACT" else None,
            "resolved": resolved,
            "fell_through": None if refused is None else [{"offer": offer, "reason": self.requirements[offer]} for offer in refused],
        }

    def world(
        self, *, position: Sequence[int | float], layout: Mapping[str, Sequence[int | float]], action: int, state: Sequence[float]
    ) -> Message:
        """The successor state as the viewer draws it."""
        return {
            "substrate": self.substrate,
            "grid": self.grid(position, layout, action),
            "agent_meters": {"agent_0": {"meters": self.meter_values(state)}},
            "last_action": action,
        }

    def stage_name(self, stage: int) -> str | None:
        """The author's name for the practised stage, or ``None`` on a level without practice."""
        return None if self._practice is None else self._practice.stage_names[stage]

    def decision(self, record: DecisionRecord, *, run_id: str, attempt: str, status: DecisionStatus, stage: int) -> Message:
        """The operator's ``state_update`` for one decision, without its place in a source."""
        entry, successor, events = record["entry"], record["successor"], record["events"]
        placed = self.substrate["rank"] > 0
        return {
            "type": "state_update",
            "decision": {
                "run_id": run_id,
                "level": self.level_name,
                "world_id": events["world_id"],
                "world_episode": events["world_episode_seq"],
                "actor": events["actor"],
                "tick": record["tick"],
                "attempt": attempt,
                "status": status,
                "optimizer_updates": entry["optimizer_updates"],
                "stage": self.stage_name(stage),
            },
            "entry": {
                "observation": self.named(entry["observation"]),
                "action_masks": entry["action_masks"],
                # JSON has no way to write the scores of a learner that has diverged.
                "q_values": [value if math.isfinite(value) else None for value in entry["q_values"]],
                "epsilon": entry["epsilon"],
                "position": entry["position"] if placed else None,
            },
            "successor": {
                "observation": self.named(successor["observation"]),
                "action_masks": successor["action_masks"],
                "position": record["position"] if placed else None,
            },
            "resolution": self.resolution(record["action"], record["interaction"]["resolved"], record["refused_offers"]),
            "offers": self.offer_rows(record["offers"]),
            "totals": totals_by_standing(status, record["episode_reward"]),
            **self.world(position=record["position"], layout=record["layout"], action=record["action"], state=record["state"]),
            "temporal": {
                "time_of_day": entry["time_of_day"],
                "interaction_progress": record["interaction_progress"],
                "agent_age": record["tick"] + 1,
                "lifetime_progress": None,
            },
            "events": events,
            "interaction": record["interaction"],
            "active_effects": record["active_effects"],
            "reward_inputs": record["reward_inputs"],
            "measurements": None,
            "reward": record["reward"],
            "cumulative_total_reward": record["episode_reward"],
            "reward_metric": "total",
            "step_reward": record["reward"],
            "cumulative_reward": record["episode_reward"],
            **{f"{name}_reward": record["components"][name] for name in REWARD_COMPONENTS},
            "terminal_id": events["terminal_id"],
            "completion_reason": "authored_terminal" if record["done"] else None,
        }


def _only(message: Mapping[Any, Any], *names: Any) -> Message:
    return {name: message[name] for name in names if name in message}


def _rows(rows: Iterable[Mapping[str, Any]], *names: str) -> list[Message]:
    return [_only(row, *names) for row in rows]


_TOTAL_NAMES = tuple(_TOTALS)
_EVENT = ("world_id", "world_episode_seq", "actor", "decision_tick", "tick", "terminal_id")


class ParticipantView:
    """The messages a participant receives. Hidden readings are left out before anything is sent.

    Every object is rebuilt from named fields, however deep it lies. Where the names are the pack's own, such as
    a meter's or an offer's, only those that the level lets the agent know are taken.
    """

    def __init__(self, level: ViewedLevel, world_id: str) -> None:
        self._level = level
        self._world_id = world_id
        self._rules: dict[str, Callable[[Message], Message]] = {
            "source": self._source,
            "connected": self._connected,
            "state_update": self._state_update,
            "status": self._status,
            "gap": lambda message: _only(message, "source_id", "first_cursor", "last_cursor", "reason"),
            "refused": lambda message: _only(message, "command", "reason"),
            "episode_start": lambda message: _only(message, "source_id", "episode"),
            "episode_end": self._episode_end,
            "model_loaded": lambda message: _only(message, "episode", "total_episodes"),
            "auto_checkpoint_mode": lambda message: _only(message, "enabled"),
            "recordings_list": self._recordings,
        }

    def __call__(self, message: Message) -> Message:
        return {**_only(message, "type", "protocol"), **self._rules[message["type"]](message)}

    def _substrate(self, substrate: Mapping[str, Any] | None) -> Message | None:
        if substrate is None:
            return None
        shown = _only(
            substrate,
            "kind",
            "rank",
            "sizes",
            "boundaries",
            "bounds",
            "boundary",
            "distance_metric",
            "topology",
            "diagonals",
            "movement_delta",
            "interaction_radius",
        )
        if substrate["kind"] == "grid":
            shown["blocked"] = self._walls(substrate["blocked"])
        if substrate["kind"] == "continuous":
            shown["action_discretization"] = steps = substrate["action_discretization"]
            if steps is not None:
                shown["action_discretization"] = _only(steps, "num_directions", "num_magnitudes")
        return shown

    def _walls(self, blocked: Sequence[Sequence[int]]) -> list[Sequence[int]] | None:
        """Every wall, or ``None`` where the agent does not observe them all. An empty list says that there are none."""
        return list(blocked) if self._level.walls_observed else None

    def _grid(self, grid: Mapping[str, Any] | None, offers: set[str] | None) -> Message | None:
        """The map with these offers, or with ``None`` where nothing says which of them the agent saw."""
        if grid is None:
            return None
        seen = None
        if offers is not None:
            seen = _rows((offer for offer in grid["affordances"] if offer["type"] in offers), "type", "icon", "x", "y")
        return {
            **_only(grid, "width", "height"),
            "blocked": self._walls(grid["blocked"]),
            "agents": _rows(grid["agents"], "id", "x", "y", "color", "last_action"),
            "affordances": seen,
        }

    def _meters(self, values: Mapping[str, Any]) -> Message:
        return {name: value for name, value in values.items() if name in self._level.exposed}

    def _source(self, message: Message) -> Message:
        held = message["retained_range"]
        return {
            **_only(message, "source_id", "kind", "run_id", "level", "world_id", "lane", "ended"),
            "retained_range": None if held is None else _only(held, "first", "last"),
            "playback": _only(message["playback"], "paused", "speed"),
            "view": "participant",
            "withheld": True,
            "worlds": [self._world_id],
            "offers": _rows(message["offers"], "name", "label", "coordinates") if self._level.offers_observed else None,
            "dependencies": None,
        }

    def _status(self, message: Message) -> Message:
        totals = message["totals"]
        return {
            **_only(message, "source_id", "attempt", "status", "world_episode", "first_cursor", "last_cursor"),
            # Why the trainer stopped can follow from readings that the agent does not have.
            "reason": None,
            "totals": None if totals is None else _only(totals, *_TOTAL_NAMES),
        }

    def _presentation(self, presentation: Mapping[str, Any] | None) -> Message | None:
        if presentation is None:
            return None
        offers = None
        if self._level.offers_observed:
            offers = {
                name: _only(entry, "label", "icon", "color")
                for name, entry in presentation["affordances"].items()
                if name in self._level.requirements
            }
        return {
            "meters": {
                name: {
                    **_only(entry, "label", "color", "critical_below", "critical_above"),
                    "format": _only(entry["format"], "kind", "symbol", "decimals"),
                }
                for name, entry in self._meters(presentation["meters"]).items()
            },
            "affordances": offers,
        }

    def _connected(self, message: Message) -> Message:
        meters = [row for row in message["meters"] if row["name"] in self._level.exposed]
        return {
            **_only(message, "auto_checkpoint_mode", "checkpoint_episode", "total_episodes"),
            **{names: _only(message[names], *self._level.action_names) for names in ("action_labels", "action_names")},
            "meters": [
                {"name": row["name"], "index": index, "bounds": _only(row["bounds"], "min", "max")} for index, row in enumerate(meters)
            ],
            "presentation": self._presentation(message["presentation"]),
            "substrate": self._substrate(message["substrate"]),
            "day_length": None,
        }

    def _seen(self, *readings: list[Message] | None) -> set[Entity]:
        """The entities whose rows are present in what the agent observed."""
        return {
            observed.reveals
            for reading in readings
            if reading is not None
            for observed, row in zip(self._level.observed_values, reading, strict=True)
            if observed.reveals is not None and observed.presence and row["value"]
        }

    def _reading(self, reading: Mapping[str, Any], known: Collection[Entity]) -> Message:
        """What the agent observed and could choose, before or after its decision.

        The policy is given a row for every slot, so none is left out. A row whose name would give away an entity
        outside ``known`` carries its slot's number instead.
        """
        observation = reading["observation"]
        named = {None, *known}
        if observation is not None:
            observation = [
                {"name": observed.name if observed.reveals in named else observed.unnamed, "value": row["value"]}
                for observed, row in zip(self._level.observed_values, observation, strict=True)
            ]
        return {**_only(reading, "action_masks", "position"), "observation": observation}

    def _state_update(self, message: Message) -> Message:
        entry, successor, events = message["entry"], message["successor"], message["events"]
        ending, interaction = events["terminal_id"], message["interaction"]
        known = self._seen(entry["observation"], successor["observation"])
        here: set[str] | None = None
        if self._level.offers_observed:
            here = set(self._level.requirements)
            known |= {("affordance", offer) for offer in here}
        elif successor["observation"] is not None:
            here = {name for kind, name in self._seen(successor["observation"]) if kind == "affordance"}
        used = {interaction[role] for role in ("resolved", "interrupted")}
        used |= {row["name"] for row in message["offers"] if row["interaction_ticks"]}
        offers = [row for row in message["offers"] if ("affordance", row["name"]) in known or row["name"] in used]
        # The readings name exactly the offers that are listed.
        known |= {("affordance", row["name"]) for row in offers}
        if not self._level.walls_observed:
            # A region's name holds one of its cells, whichever cells the agent saw.
            known = {entity for entity in known if entity[0] != "structure"}
        counts = ("name", "occupied_ticks", "arrivals", "uncounted", "interaction_ticks", "interruptions", "completions")
        return {
            **_only(message, "source_id", "cursor", "latest_cursor", "last_action", "episode_id"),
            **_only(message, "reward", "cumulative_total_reward", "completion_reason", "terminal_id"),
            "decision": {
                **_only(message["decision"], "run_id", "level", "world_id", "world_episode", "actor", "tick", "attempt", "status"),
                "optimizer_updates": None,
                "stage": None,
            },
            "entry": {**self._reading(entry, known), "q_values": None, "epsilon": None},
            "successor": self._reading(successor, known),
            "resolution": {**_only(message["resolution"], "attempted", "resolved"), "fell_through": None},
            "interaction": _only(interaction, "resolved", "completed", "interrupted", "elapsed_ticks"),
            "offers": [{**row, "available": None} for row in _rows(offers, *counts)],
            "totals": _only(message["totals"], *_TOTAL_NAMES),
            "substrate": self._substrate(message["substrate"]),
            "grid": self._grid(message["grid"], here),
            "agent_meters": {"agent_0": {"meters": self._meters(message["agent_meters"]["agent_0"]["meters"])}},
            "temporal": {
                "time_of_day": None,
                "interaction_progress": None,
                "agent_age": message["temporal"]["agent_age"],
                "lifetime_progress": None,
            },
            # Events that did not end the episode are withheld, so without an ending there is nothing to say.
            "events": {**_only(events, *_EVENT), "matched": None if ending is None else [ending]},
            "reward_metric": "total",
            "step_reward": message["reward"],
            "cumulative_reward": message["cumulative_total_reward"],
        }

    def _episode_end(self, message: Message) -> Message:
        endings = [events for events in message["events"] if events["terminal_id"] is not None]
        return {
            **_only(message, "source_id", "episode", "steps", "total_reward", "reason", "terminal_id"),
            "reward_metric": "total",
            "reward_metric_total": message["total_reward"],
            "events": [{**_only(events, *_EVENT), "matched": [events["terminal_id"]]} for events in endings] or None,
            "measurements": None,
            "final_meters": self._meters(message["final_meters"]),
            "affordance_stats": _rows((row for row in message["affordance_stats"] if row["count"]), "name", "count"),
        }

    def _recordings(self, message: Message) -> Message:
        names = (
            "run_id",
            "lane",
            "world_id",
            "episode_id",
            "live_transitions",
            "total_reward",
            "completion_reason",
            "terminal_id",
            "timestamp",
        )
        return {"recordings": _rows((row for row in message["recordings"] if row["world_id"] == self._world_id), *names)}
