"""Viewer protocol 6.0.0: what the server says, and what each audience may read.

``ViewedLevel`` turns a decision into the operator's message, whichever source it came from. The operator sees
everything. ``ParticipantView`` rebuilds each message from the fields a participant may have: what the agent
itself observes, its legality, choice, payment and public results. It copies allowed fields and never removes
forbidden ones, so a new field or message stays withheld until someone allows it here.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, get_args

from townlet.demo.attempts import AttemptStatus
from townlet.demo.decision_record import REWARD_COMPONENTS, DecisionRecord
from townlet.demo.presentation import build_bar_roster, presentation_payload
from townlet.substrate.description import SubstrateDescription
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.dto.token_spec import TokenSpec

VIEWER_PROTOCOL = "6.0.0"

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


def declared_dependencies(compiled: CompiledUniverse, level_name: str) -> list[dict[str, str]]:
    """What the level's declarations could change: ``{variable, writer, kind}`` per possible writer.

    The compiler does not publish this list yet. Return it here once it does.
    """
    return []


def observation_names(spec: TokenSpec) -> tuple[str, ...]:
    """One name per compact observation value, from the compiled layout: ``type[binding].feature``."""
    layout = spec.compact_layout()
    names: list[str] = []
    for token_type in spec.types:
        features = layout.get_type(token_type.type_name)
        assert features is not None
        for binding in token_type.slot_bindings:
            # A dynamic slot is bound to a filler at runtime, so only its number is a fact of the layout.
            subject = binding.filler_ref if binding.filler_kind == "static" else str(binding.slot_index)
            names.extend(f"{token_type.type_name}[{subject}].{feature}" for feature in features.dynamic_features)
    return tuple(names)


class ViewedLevel:
    """One served level's declarations, and the operator's messages about it."""

    def __init__(self, compiled: CompiledUniverse, level_name: str, substrate: SubstrateDescription, *, action_names: Mapping[int, str]):
        level = compiled.get_level(level_name)
        self.level_name = level_name
        self.substrate = substrate
        self.action_names = action_names
        self.observation_names = observation_names(level.token_spec)
        self.meters = build_bar_roster(compiled, level_name)
        self.presentation = presentation_payload(compiled.presentation)
        self.dependencies = declared_dependencies(compiled, level_name)
        deployed = set(level.settings.enabled_affordances)
        #: The authored requirement of each deployed offer, ``None`` where it has none.
        self.requirements = {entry.name: entry.requires for entry in level.affordances.affordances if entry.name in deployed}
        self.exposed = frozenset(variable.id for variable in level.vfs_variables if "agent" in variable.exposed_to)
        published = {token_type.type_name for token_type in level.token_spec.types if token_type.capacity}
        everywhere = level.settings.active_vision == "global"
        #: Whether the agent observes every offer, or every wall, wherever it stands.
        self.offers_observed = everywhere and "affordance" in published
        self.walls_observed = everywhere and "structure" in published

    def offers(self, layout: Mapping[str, Sequence[int | float]] | None) -> list[Message]:
        """Every deployed offer with its place in this episode, or ``None`` before the episode or without places."""
        declared = {} if self.presentation is None else self.presentation["affordances"]
        placed = {} if layout is None else layout
        return [
            {
                "name": name,
                "label": declared[name]["label"] if name in declared else name,
                "coordinates": list(placed[name]) if placed.get(name) else None,
            }
            for name in self.requirements
        ]

    def named(self, observation: Sequence[float] | None) -> list[Message] | None:
        if observation is None:
            return None
        return [{"name": name, "value": value} for name, value in zip(self.observation_names, observation, strict=True)]

    def meter_values(self, state: Sequence[float]) -> dict[str, float]:
        """Each drawn variable's value, from the agent state roster."""
        return {row["name"]: float(state[row["index"]]) for row in self.meters}

    def icon(self, offer: str) -> str | None:
        """The declared icon, or ``None``. No offer gets one from its name."""
        entry = None if self.presentation is None else self.presentation["affordances"].get(offer)
        return None if entry is None else entry["icon"]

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

    def decision(self, record: DecisionRecord, *, run_id: str, attempt: str, status: DecisionStatus, stage: int | None) -> Message:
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
                "stage": stage,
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
            "offers": record["offers"],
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


def _only(message: Mapping[str, Any], *names: str) -> Message:
    return {name: message[name] for name in names if name in message}


class ParticipantView:
    """The messages a participant receives. Hidden readings are left out before anything is sent."""

    def __init__(self, level: ViewedLevel, world_id: str) -> None:
        self._level = level
        self._world_id = world_id
        self._rules: dict[str, Callable[[Message], Message]] = {
            "source": self._source,
            "connected": self._connected,
            "state_update": self._state_update,
            "status": lambda message: _only(message, "source_id", "attempt", "status", "first_cursor", "last_cursor", "totals"),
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
        walls: Message = {} if "blocked" not in substrate or self._level.walls_observed else {"blocked": []}
        return {**substrate, **walls}

    def _meters(self, values: Mapping[str, Any]) -> Message:
        return {name: value for name, value in values.items() if name in self._level.exposed}

    def _source(self, message: Message) -> Message:
        identity = _only(message, "source_id", "kind", "run_id", "level", "world_id", "lane", "retained_range", "playback")
        return {
            **identity,
            "view": "participant",
            "withheld": True,
            "worlds": [self._world_id],
            "offers": message["offers"] if self._level.offers_observed else [],
            "dependencies": [],
        }

    def _connected(self, message: Message) -> Message:
        presentation = message["presentation"]
        if presentation is not None:
            presentation = {
                "meters": self._meters(presentation["meters"]),
                "affordances": (
                    {name: entry for name, entry in presentation["affordances"].items() if name in self._level.requirements}
                    if self._level.offers_observed
                    else {}
                ),
            }
        meters = [row for row in message["meters"] if row["name"] in self._level.exposed]
        return {
            **_only(message, "action_labels", "action_names", "auto_checkpoint_mode", "checkpoint_episode", "total_episodes"),
            "meters": [{**row, "index": index} for index, row in enumerate(meters)],
            "presentation": presentation,
            "substrate": self._substrate(message["substrate"]),
            "day_length": None,
        }

    def _seen(self, *readings: list[Message] | None) -> set[str]:
        """The offers whose rows are present in what the agent observed."""
        values = {row["name"]: row["value"] for reading in readings for row in reading or () if row["value"]}
        return {offer for offer in self._level.requirements if f"affordance[{offer}].presence" in values}

    def _state_update(self, message: Message) -> Message:
        entry, successor, events = message["entry"], message["successor"], message["events"]
        ending = events["terminal_id"]
        here = self._seen(successor["observation"])
        known = set(self._level.requirements) if self._level.offers_observed else here | self._seen(entry["observation"])
        used = {message["interaction"][role] for role in ("resolved", "interrupted")}
        grid = message["grid"]
        if grid is not None:
            shown = set(self._level.requirements) if self._level.offers_observed else here
            grid = {
                **grid,
                "blocked": grid["blocked"] if self._level.walls_observed else [],
                "affordances": [offer for offer in grid["affordances"] if offer["type"] in shown],
            }
        return {
            **_only(message, "source_id", "cursor", "latest_cursor", "last_action", "interaction", "totals"),
            **_only(message, "reward", "cumulative_total_reward", "completion_reason", "terminal_id", "episode_id"),
            "decision": {**message["decision"], "optimizer_updates": None, "stage": None},
            "entry": {**_only(entry, "observation", "action_masks", "position"), "q_values": None, "epsilon": None},
            "successor": _only(successor, "observation", "action_masks", "position"),
            "resolution": {**_only(message["resolution"], "attempted", "resolved"), "fell_through": []},
            "offers": [
                {**offer, "available": None} for offer in message["offers"] if offer["name"] in known | used or offer["interaction_ticks"]
            ],
            "substrate": self._substrate(message["substrate"]),
            "grid": grid,
            "agent_meters": {agent: {"meters": self._meters(row["meters"])} for agent, row in message["agent_meters"].items()},
            "temporal": {
                "time_of_day": None,
                "interaction_progress": None,
                "agent_age": message["temporal"]["agent_age"],
                "lifetime_progress": None,
            },
            "events": {**events, "matched": [] if ending is None else [ending]},
            "reward_metric": "total",
            "step_reward": message["reward"],
            "cumulative_reward": message["cumulative_total_reward"],
        }

    def _episode_end(self, message: Message) -> Message:
        endings = [{**events, "matched": [events["terminal_id"]]} for events in message["events"] if events["terminal_id"] is not None]
        return {
            **_only(message, "source_id", "episode", "steps", "total_reward", "reason", "terminal_id"),
            "reward_metric": "total",
            "reward_metric_total": message["total_reward"],
            "events": endings,
            "measurements": None,
            "final_meters": self._meters(message["final_meters"]),
            "affordance_stats": [row for row in message["affordance_stats"] if row["count"]],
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
        return {"recordings": [_only(row, *names) for row in message["recordings"] if row["world_id"] == self._world_id]}
