"""Required current-format recording DTOs and canonical eligible reward ledgers."""

import math
import re
import struct
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, fields
from typing import Annotated, TypedDict, cast, get_args

from pydantic import Field, TypeAdapter

from townlet.config.drive_config import TERM_ID_PATTERN
from townlet.config.measures_config import EpisodeLength, MeasuresConfig, TerminalRate
from townlet.environment.reward_ledger import accumulate, derive_composition, require_composition
from townlet.numeric import require_float32
from townlet.substrate.description import SubstrateDescription
from townlet.training.episode import NativeCompletionReason, require_terminal_ending
from townlet.universe.compilers.terminals import EventRecord, validate_event_record

RecordedPosition = tuple[int | float, ...]


class RecordedInteraction(TypedDict):
    """Resolution of the recorded action at the entry tick, including any displaced commitment."""

    resolved: str | None
    completed: bool
    interrupted: str | None
    elapsed_ticks: int


class RecordedEffect(TypedDict):
    """Operator reading at the successor. All identities are local to the recorded world and episode."""

    effect: str
    instance: int
    scope: str
    subject_slot: int | None
    item_instance: int | None
    duration_remaining: int
    elapsed_ticks: int
    intensity: float


RECORDING_FORMAT_VERSION = 11
_FLOAT32 = struct.Struct("!f")
_TERM_PRODUCT = struct.Struct("!fff")
_SUBSTRATE_ADAPTER: TypeAdapter[SubstrateDescription] = TypeAdapter(Annotated[SubstrateDescription, Field(discriminator="kind")])


def _validate_substrate(value: object) -> SubstrateDescription:
    description = _SUBSTRATE_ADAPTER.validate_python(value)
    rank = description["rank"]
    if description["kind"] == "grid":
        sizes = description["sizes"]
        if rank < 2 or len(sizes) != rank or len(description["boundaries"]) != rank or any(size <= 0 for size in sizes):
            raise ValueError("Recording grid rank, sizes and boundaries disagree")
        walls = [tuple(cell) for cell in description["blocked"]]
        if walls != sorted(set(walls)) or any(
            len(cell) != rank or any(not 0 <= coordinate < size for coordinate, size in zip(cell, sizes)) for cell in walls
        ):
            raise ValueError("Recording walls must be unique, sorted, in-bounds grid cells")
    elif description["kind"] == "continuous":
        bounds = description["bounds"]
        if rank < 1 or len(bounds) != rank or any(len(pair) != 2 or pair[0] >= pair[1] for pair in bounds):
            raise ValueError("Recording continuous rank and bounds disagree")
    return description


def finite_recording_reward(value: object) -> float:
    if type(value) not in (int, float):
        raise ValueError("Recording value must be numeric and not bool")
    try:
        result = float(cast(int | float, value))
    except OverflowError as error:
        raise ValueError("Recording value must be finite") from error
    if not math.isfinite(result):
        raise ValueError("Recording value must be finite")
    return result


def build_recording_reward_payload(
    *, total: object, extrinsic: object, intrinsic: object, shaping: object, adjustment: object, composition: object
) -> dict[str, float]:
    values = {
        "reward": finite_recording_reward(total),
        "extrinsic_reward": finite_recording_reward(extrinsic),
        "intrinsic_reward": finite_recording_reward(intrinsic),
        "shaping_reward": finite_recording_reward(shaping),
        "adjustment_reward": finite_recording_reward(adjustment),
        "composition_reward": finite_recording_reward(composition),
    }
    # Compare the original residual. Converting a stored integer to float
    # first could round an inexact value onto the expected residual.
    require_composition(
        values["reward"],
        values["extrinsic_reward"],
        values["intrinsic_reward"],
        values["shaping_reward"],
        values["adjustment_reward"],
        cast(float, composition),
    )
    return values


def _count(value: object, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"Recording {name} must be a nonnegative integer")


def _validate_effects(rows: Sequence[RecordedEffect]) -> tuple[RecordedEffect, ...]:
    if not isinstance(rows, (tuple, list)):
        raise ValueError("Recording active effects must be a sequence")
    instances: set[int] = set()
    for row in rows:
        if not isinstance(row, dict) or row.keys() != RecordedEffect.__required_keys__:
            raise ValueError("Recording effect requires the current instance and subject fields")
        if type(row["effect"]) is not str or not row["effect"]:
            raise ValueError("Recording effect must have a name")
        _count(row["instance"], "effect instance")
        if row["instance"] in instances:
            raise ValueError("Recording effect instance must be unique within a frame")
        instances.add(row["instance"])
        _count(row["elapsed_ticks"], "effect elapsed ticks")
        _count(row["duration_remaining"], "effect remaining ticks")
        if not row["duration_remaining"]:
            raise ValueError("Recording active effect has expired")
        finite_recording_reward(row["intensity"])
        scope = row["scope"]
        if scope not in ("agent", "global", "affordance", "item"):
            raise ValueError("Recording effect has an unknown scope")
        if scope == "global":
            if row["subject_slot"] is not None:
                raise ValueError("Recording global effect cannot have a subject slot")
        else:
            _count(row["subject_slot"], "effect subject slot")
            if scope == "agent" and row["subject_slot"] != 0:
                raise ValueError("Recording agent effect must belong to this world's actor")
        if scope == "item":
            _count(row["item_instance"], "effect item instance")
        elif row["item_instance"] is not None:
            raise ValueError("Recording effect cannot carry an item instance outside item scope")
    return tuple(row.copy() for row in rows)


def _position(value: object) -> RecordedPosition:
    if not isinstance(value, (tuple, list)):
        raise ValueError("Recording position must be a coordinate sequence")
    for coordinate in value:
        if type(coordinate) is int and coordinate >= 0:
            continue
        if type(coordinate) is float and math.isfinite(coordinate):
            continue
        raise ValueError("Recording coordinates must be nonnegative integers or finite float64 values")
    return tuple(value)


def _validate_position_kind(position: RecordedPosition, substrate: SubstrateDescription) -> None:
    if len(position) != substrate["rank"]:
        raise ValueError("Recording positions and arena rank disagree")
    coordinate_type = float if substrate["kind"] == "continuous" else int
    if any(type(coordinate) is not coordinate_type for coordinate in position):
        raise ValueError(f"Recording {substrate['kind']} coordinates must be {coordinate_type.__name__} values")


def _validate_start(value: object, substrate: SubstrateDescription) -> tuple[RecordedPosition, ...]:
    """The one position where the episode began, or none in a world without places."""
    if substrate["rank"] == 0:
        if value is not None:
            raise ValueError("Recording start position must be null in a world without places")
        return ()
    if value is None:
        raise ValueError("Recording requires the position where its episode began")
    start = _position(value)
    _validate_position_kind(start, substrate)
    return (start,)


def validate_affordance_layout(value: object) -> dict[str, RecordedPosition]:
    if not isinstance(value, dict) or any(type(name) is not str or not name for name in value):
        raise ValueError("Recording affordance layout must be flat named positions")
    layout = {name: _position(position) for name, position in value.items()}
    if len({len(position) for position in layout.values()}) > 1:
        raise ValueError("Recording affordance position dimensions disagree")
    return layout


def _named_counts(value: object) -> None:
    if not isinstance(value, dict) or any(type(name) is not str for name in value):
        raise ValueError("Recording counters require named integer counts")
    for count in value.values():
        _count(count, "count")


def _round_binary32(value: float) -> float:
    """Match one runtime operation, including legitimate underflow to zero."""
    try:
        return float(_FLOAT32.unpack(_FLOAT32.pack(value))[0])
    except OverflowError as exc:
        raise ValueError("Recorded calculation exceeds the float32 range") from exc


def _observed_binary32(value: object, field: str) -> float:
    number = finite_recording_reward(value)
    if number != value or _round_binary32(number) != value:
        raise ValueError(f"Recorded {field} must be an exact float32 reading")
    return number


def _validate_inputs(step: RecordedStep) -> None:
    inputs = step.reward_inputs
    if type(inputs) is not dict or set(inputs) != {"terms", "subtotal", "novelty"} or type(inputs["terms"]) is not list:
        raise ValueError("Recording requires realised terms, subtotal and novelty")
    subtotal = _observed_binary32(inputs["subtotal"], "subtotal")
    if step.reward - subtotal != step.adjustment_reward:
        raise ValueError("Recording adjustment disagrees with the delivered amount and subtotal")
    ids: set[str] = set()
    balances = {"extrinsic": 0.0, "shaping": 0.0}
    for term in inputs["terms"]:
        if (
            type(term) is not dict
            or set(term) != {"id", "ledger", "fired", "value", "weight", "contribution"}
            or type(term["fired"]) is not bool
        ):
            raise ValueError("Recording requires each term's identity, ledger, eligibility, value, weight and contribution")
        name, ledger = term["id"], term["ledger"]
        if type(name) is not str or not re.fullmatch(TERM_ID_PATTERN, name) or name in ids:
            raise ValueError("Recording requires distinct term names")
        if ledger not in ("extrinsic", "shaping"):
            raise ValueError(f"Recording term {name!r} names an unknown ledger")
        ids.add(name)
        value = finite_recording_reward(term["value"])
        weight = finite_recording_reward(term["weight"])
        paid = finite_recording_reward(term["contribution"])
        # Two binary32 operands multiply exactly in binary64. Round the product
        # once, preserving valid underflow to zero just as the runtime does.
        try:
            expected = _TERM_PRODUCT.unpack(_TERM_PRODUCT.pack(value, weight, value * weight))
        except OverflowError as exc:
            raise ValueError(f"Recording term {name!r} exceeds the float32 range") from exc
        if expected != (term["value"], term["weight"], term["contribution"]):
            raise ValueError(f"Recording term {name!r} must contain float32 inputs and their realised product")
        if not term["fired"] and (value or paid):
            raise ValueError("An ineligible term cannot contribute")
        balances[ledger] = _round_binary32(balances[ledger] + paid)
    if (balances["extrinsic"], balances["shaping"]) != (step.extrinsic_reward, step.shaping_reward):
        raise ValueError("Recording term contributions disagree with the extrinsic or shaping ledger")

    novelty = inputs["novelty"]
    if (
        type(novelty) is not dict
        or set(novelty) != {"fired", "raw", "base_weight", "base_weighted", "scale", "weight"}
        or type(novelty["fired"]) is not bool
    ):
        raise ValueError("Recording requires realised novelty eligibility, inputs and weights")
    raw, weighted, scale, weight = (_observed_binary32(novelty[key], key) for key in ("raw", "base_weighted", "scale", "weight"))
    if scale < 0:
        raise ValueError("Recording novelty scale cannot be negative")
    intrinsic = 0.0
    if novelty["base_weight"] is None:
        if novelty["fired"] or weighted:
            raise ValueError("Recording without a novelty provider cannot pay novelty")
    else:
        base = finite_recording_reward(novelty["base_weight"])
        if not 0 <= base <= 1:
            raise ValueError("Recording novelty base weight must be between zero and one")
        coefficient = require_float32(base, field="base_weight")
        if weighted != _round_binary32(raw * coefficient):
            raise ValueError("Recorded raw novelty disagrees with its base weight")
        if novelty["fired"]:
            scaled = _round_binary32(raw * scale)
            intrinsic = _round_binary32(_round_binary32(scaled * coefficient) * weight)
    if intrinsic != step.intrinsic_reward:
        raise ValueError("Recording novelty inputs disagree with the intrinsic ledger")
    ordinary = _round_binary32(balances["extrinsic"] + intrinsic)
    if _round_binary32(ordinary + balances["shaping"]) != subtotal:
        raise ValueError("Recording reward subtotal disagrees with the component ledgers")


def _validate_measurements(readings: dict, episode: EpisodeMetadata) -> None:
    if type(readings) is not dict or set(readings) != {"measures_hash", "measure_declarations", "aggregates", "measures", "world_count"}:
        raise ValueError("Recording requires a measurement identity, declarations, world count, aggregates and samples")
    if type(readings["measures_hash"]) is not str or not re.fullmatch(r"[0-9a-f]{64}", readings["measures_hash"]):
        raise ValueError("Invalid recording measures_hash")
    world_count = readings["world_count"]
    _count(world_count, "world count")
    if not world_count:
        raise ValueError("Recording requires a nonempty world population")
    declarations = MeasuresConfig.model_validate({"measures": readings["measure_declarations"]}).measures
    for column in ("aggregates", "measures"):
        if type(readings[column]) is not dict or set(readings[column]) != set(declarations):
            raise ValueError("Recording measurement names disagree")
    eligible = episode.completion_reason in ("authored_terminal", "cap")
    for name, declaration in declarations.items():
        aggregate, value = readings["aggregates"][name], readings["measures"][name]
        if type(aggregate) is not dict or set(aggregate) != {"samples", "excluded", "value"}:
            raise ValueError("Recording requires a measurement aggregate, sample count and exclusions")
        for key in ("samples", "excluded"):
            _count(aggregate[key], key)
        samples = aggregate["samples"]
        if samples + aggregate["excluded"] != world_count:
            raise ValueError(f"Recording measure {name!r} disagrees with the world count")
        source = declaration.source
        result = aggregate["value"]
        if samples:
            finite_recording_reward(result)
            if isinstance(source, TerminalRate) and (not 0 <= result <= 1 or round(result * samples) / samples != result):
                raise ValueError(f"Recording measure {name!r} is not a rate over the selected worlds")
            if isinstance(source, EpisodeLength):
                if declaration.aggregate.by == "mean":
                    # Every scored world has completed at least one live transition.
                    # The recorded lane, if selected, contributes its known duration.
                    minimum = samples
                    if value is not None:
                        minimum += episode.live_transitions - 1
                    total = result * samples
                    if not math.isfinite(total) or round(total) < minimum or round(total) / samples != result:
                        raise ValueError(f"Recording measure {name!r} has an invalid duration mean")
                elif result < 1 or int(result) != result:
                    raise ValueError(f"Recording measure {name!r} has an invalid duration")
        elif result != declaration.empty or (result is not None and type(result) not in (float, int)):
            raise ValueError("Recording aggregate disagrees with the declared empty value")
        selection = declaration.select.strip()
        if value is None:
            if not aggregate["excluded"] or (eligible and selection == "true"):
                raise ValueError("Recording excludes a mandatory sample or has no exclusion")
            continue
        if not eligible or not samples or selection == "false":
            raise ValueError("Recording cannot score an ineligible lane")
        finite_recording_reward(value)
        if isinstance(source, EpisodeLength) and value != episode.live_transitions:
            raise ValueError(f"Recording measure {name!r} disagrees with its lane duration")
        if isinstance(source, TerminalRate):
            matched = float(source.terminal == episode.terminal_id)
            if value != matched or not matched <= round(result * samples) <= samples - 1 + matched:
                raise ValueError(f"Recording measure {name!r} disagrees with its selected stop")
        if samples == 1 and result != value:
            raise ValueError(f"Recording measure {name!r} disagrees with its only sample")
        if (declaration.aggregate.by == "min" and result > value) or (declaration.aggregate.by == "max" and result < value):
            raise ValueError(f"Recording measure {name!r} disagrees with its aggregate")


@dataclass(frozen=True, slots=True)
class RecordedStep:
    """One entry-eligible transition with canonical total and composed contributors."""

    step: int
    position: RecordedPosition
    state: tuple[float, ...]  # The agent state roster (stored agent scalars), in state_names order. Empty without one.
    action: int
    interaction: RecordedInteraction
    active_effects: tuple[RecordedEffect, ...]
    events: EventRecord
    reward_inputs: dict
    action_masks: tuple[bool, ...]
    successor_action_masks: tuple[bool, ...]
    reward: float
    extrinsic_reward: float
    intrinsic_reward: float  # Effective DAC contributor, already weighted and modulated.
    shaping_reward: float
    adjustment_reward: float
    composition_reward: float
    done: bool  # Actual MDP terminal flag; caller truncation does not fabricate it.
    q_values: tuple[float, ...] | None
    epsilon: float | None = None
    time_of_day: int | None = None
    interaction_progress: float | None = None

    def __post_init__(self) -> None:
        _count(self.step, "step")
        _count(self.action, "action")
        facts = self.interaction
        if not isinstance(facts, dict) or set(facts) != {"resolved", "completed", "interrupted", "elapsed_ticks"}:
            raise ValueError("Recording interaction must identify its resolution, completion, interruption and elapsed ticks")
        for subject in (facts["resolved"], facts["interrupted"]):
            if subject is not None and (type(subject) is not str or not subject):
                raise ValueError("Recording interaction subjects must be names or null")
        _count(facts["elapsed_ticks"], "elapsed interaction ticks")
        if type(facts["completed"]) is not bool or (facts["resolved"] is None) != (facts["elapsed_ticks"] == 0):
            raise ValueError("Recording interaction progress disagrees with its resolution")
        if facts["completed"] and facts["resolved"] is None:
            raise ValueError("Recording completion requires a resolved interaction")
        object.__setattr__(self, "interaction", facts.copy())
        object.__setattr__(self, "active_effects", _validate_effects(self.active_effects))
        _position(self.position)
        if not isinstance(self.state, (tuple, list)):
            raise ValueError("Recording state must be a sequence")
        for value in self.state:
            finite_recording_reward(value)
        if type(self.done) is not bool:
            raise ValueError("Recording done must be bool")
        build_recording_reward_payload(
            total=self.reward,
            extrinsic=self.extrinsic_reward,
            intrinsic=self.intrinsic_reward,
            shaping=self.shaping_reward,
            adjustment=self.adjustment_reward,
            composition=self.composition_reward,
        )
        if self.q_values is not None:
            if not isinstance(self.q_values, (tuple, list)):
                raise ValueError("Recording Q-values must be a sequence")
            for value in self.q_values:
                finite_recording_reward(value)
        validate_event_record(self.events)
        if self.events["decision_tick"] != self.step or self.done != (self.events["terminal_id"] is not None):
            raise ValueError("Recording event tick or selected stop disagrees with its step")
        _validate_inputs(self)
        object.__setattr__(self, "events", deepcopy(self.events))
        object.__setattr__(self, "reward_inputs", deepcopy(self.reward_inputs))
        for mask in (self.action_masks, self.successor_action_masks):
            if not isinstance(mask, (tuple, list)) or not mask or any(type(value) is not bool for value in mask):
                raise ValueError("Recording action masks must contain bools")
        if (
            len(self.action_masks) != len(self.successor_action_masks)
            or self.action >= len(self.action_masks)
            or not self.action_masks[self.action]
        ):
            raise ValueError("Recording action and legal mask widths disagree")
        if not self.done and not any(self.successor_action_masks):
            raise ValueError("Recording live successor requires a legal action")
        if self.epsilon is not None:
            finite_recording_reward(self.epsilon)
        if self.time_of_day is not None:
            _count(self.time_of_day, "time of day")
        if self.interaction_progress is not None:
            finite_recording_reward(self.interaction_progress)


@dataclass(frozen=True, slots=True)
class EpisodeMetadata:
    """An owned episode summary of eligible canonical rewards and completion."""

    episode_id: int
    world_id: str
    world_episode_seq: int
    measurements: dict | None
    live_transitions: int
    completion_reason: NativeCompletionReason
    terminal_id: str | None
    total_reward: float
    extrinsic_reward: float
    intrinsic_reward: float
    shaping_reward: float
    adjustment_reward: float
    composition_reward: float
    curriculum_stage: int
    epsilon: float
    intrinsic_weight: float  # Context only; recorded intrinsic is not reweighted.
    timestamp: float
    affordance_layout: dict[str, RecordedPosition]
    substrate: SubstrateDescription
    state_names: tuple[str, ...]  # The agent state roster, in recorded frame-lane order.
    # Each state lane's declared (low, high), or None for an unbounded variable: a recording renders
    # without its pack.
    state_bounds: tuple[tuple[float, float] | None, ...]
    affordance_visits: dict[str, int]  # Successful interaction ticks. Each step's interaction holds the completions.
    custom_action_uses: dict[str, int]

    def __post_init__(self) -> None:
        _count(self.episode_id, "episode id")
        _count(self.world_episode_seq, "world episode sequence")
        if type(self.world_id) is not str or not self.world_id:
            raise ValueError("A recording requires its world ID")
        _count(self.live_transitions, "live transitions")
        if self.live_transitions == 0:
            raise ValueError("A recording requires eligible frames")
        _count(self.curriculum_stage, "curriculum stage")
        if type(self.completion_reason) is not str or self.completion_reason not in get_args(NativeCompletionReason):
            raise ValueError("Unsupported recording completion reason")
        require_terminal_ending(self.completion_reason, self.terminal_id)
        if self.measurements is not None:
            _validate_measurements(self.measurements, self)
            object.__setattr__(self, "measurements", deepcopy(self.measurements))
        require_composition(
            self.total_reward,
            self.extrinsic_reward,
            self.intrinsic_reward,
            self.shaping_reward,
            self.adjustment_reward,
            self.composition_reward,
        )
        for value in (self.epsilon, self.intrinsic_weight, self.timestamp):
            finite_recording_reward(value)
        layout = validate_affordance_layout(self.affordance_layout)
        if (
            not isinstance(self.state_names, (list, tuple))
            or any(type(name) is not str or not name for name in self.state_names)
            or len(set(self.state_names)) != len(self.state_names)
        ):
            raise ValueError("Recording state names must be a sequence of distinct names")
        object.__setattr__(self, "state_names", tuple(self.state_names))
        object.__setattr__(self, "state_bounds", _state_bounds(self.state_bounds, len(self.state_names)))
        substrate = _validate_substrate(self.substrate)
        for position in layout.values():
            _validate_position_kind(position, substrate)
        object.__setattr__(self, "substrate", substrate)
        _named_counts(self.affordance_visits)
        _named_counts(self.custom_action_uses)
        object.__setattr__(self, "affordance_layout", layout)
        object.__setattr__(self, "affordance_visits", dict(self.affordance_visits))
        object.__setattr__(self, "custom_action_uses", dict(self.custom_action_uses))


def _state_bounds(bounds: object, width: int) -> tuple[tuple[float, float] | None, ...]:
    """One entry per state lane: None (unbounded), or an ordered pair of finite numbers."""
    if not isinstance(bounds, (list, tuple)) or len(bounds) != width:
        raise ValueError("Recording state bounds must give one entry per state name")
    lanes: list[tuple[float, float] | None] = []
    for entry in bounds:
        if entry is None:
            lanes.append(None)
            continue
        if (
            not isinstance(entry, (list, tuple))
            or len(entry) != 2
            or any(isinstance(bound, bool) or not isinstance(bound, (int, float)) or not math.isfinite(bound) for bound in entry)
            or not entry[0] < entry[1]
        ):
            raise ValueError("Recording state bounds must be null or an ordered pair of finite numbers")
        lanes.append((float(entry[0]), float(entry[1])))
    return tuple(lanes)


def _require_fields(data: object, model: type) -> dict:
    if not isinstance(data, dict) or set(data) != {field.name for field in fields(model)}:
        raise ValueError(f"Unsupported {model.__name__} fields")
    return dict(data)


def deserialize_step(data: dict) -> RecordedStep:
    """Deserialize the exact current shape without mutating the caller's payload."""
    candidate = _require_fields(data, RecordedStep)
    candidate["position"] = _position(candidate["position"])
    for key in ("state", "q_values", "action_masks", "successor_action_masks"):
        if candidate[key] is not None:
            if not isinstance(candidate[key], (list, tuple)):
                raise ValueError(f"Recording {key} must be a sequence")
            candidate[key] = tuple(candidate[key])
    return RecordedStep(**candidate)


def deserialize_metadata(data: dict) -> EpisodeMetadata:
    """Deserialize exact metadata with an owned flat named-position mapping."""
    candidate = _require_fields(data, EpisodeMetadata)
    return EpisodeMetadata(**candidate)


def reconcile_recording_episode(metadata: Mapping[str, object], steps: Sequence[Mapping[str, object]]) -> None:
    if not steps:
        raise ValueError("A recording must contain eligible frames")
    # These use the same readings and arithmetic as the episode owner, so
    # they must agree exactly. Episode composition is not a sum of frame residuals.
    frame_to_metadata = {
        "reward": "total_reward",
        "extrinsic_reward": "extrinsic_reward",
        "intrinsic_reward": "intrinsic_reward",
        "shaping_reward": "shaping_reward",
        "adjustment_reward": "adjustment_reward",
    }
    frames = [
        build_recording_reward_payload(
            total=row["reward"],
            extrinsic=row["extrinsic_reward"],
            intrinsic=row["intrinsic_reward"],
            shaping=row["shaping_reward"],
            adjustment=row["adjustment_reward"],
            composition=row["composition_reward"],
        )
        for row in steps
    ]
    expected = {metadata_key: accumulate(frame[frame_key] for frame in frames) for frame_key, metadata_key in frame_to_metadata.items()}
    expected["composition_reward"] = derive_composition(
        expected["total_reward"],
        expected["extrinsic_reward"],
        expected["intrinsic_reward"],
        expected["shaping_reward"],
        expected["adjustment_reward"],
    )
    for key, total in expected.items():
        stored = metadata[key]
        finite_recording_reward(stored)
        if stored != total:
            raise ValueError(f"Recording {key} differs from its eligible frames")


class UnsupportedRecordingFormatError(ValueError):
    """The artifact declares a format this reader does not support."""


def require_recording_format(data: object) -> dict:
    """Check the artifact version before interpreting any format-specific fields."""
    if not isinstance(data, dict) or "version" not in data:
        raise ValueError("Recording payload has no format version")
    if type(data["version"]) is not int or data["version"] != RECORDING_FORMAT_VERSION:
        raise UnsupportedRecordingFormatError(
            f"Unsupported recording format version {data['version']!r}; expected {RECORDING_FORMAT_VERSION}"
        )
    return data


def validate_recording_episode(data: object, *, expected_episode_id: int) -> None:
    """Validate local candidates completely before writer output or replay installation."""
    data = require_recording_format(data)
    if set(data) != {"version", "metadata", "start_position", "steps", "affordances"}:
        raise ValueError("Unsupported recording payload fields")
    metadata = deserialize_metadata(data["metadata"])
    if metadata.episode_id != expected_episode_id:
        raise ValueError("Recording episode identity mismatch")
    if not isinstance(data["steps"], list) or len(data["steps"]) != metadata.live_transitions:
        raise ValueError("Recording frame count must equal eligible live transitions")
    steps = [deserialize_step(row) for row in data["steps"]]
    substrate = metadata.substrate
    layout = validate_affordance_layout(data["affordances"])
    for position in layout.values():
        _validate_position_kind(position, substrate)
    if layout != metadata.affordance_layout:
        raise ValueError("Recording affordance layouts disagree")
    start = _validate_start(data["start_position"], substrate)
    rank = len(steps[0].position)
    if any(len(step.position) != rank or step.step != index for index, step in enumerate(steps)):
        raise ValueError("Recording frame indices or position dimensions disagree")
    if any(len(position) != rank for position in layout.values()):
        raise ValueError("Recording frame and affordance position dimensions disagree")
    if any(len(step.state) != len(metadata.state_names) for step in steps):
        raise ValueError("Recording frame state width differs from its state names")
    if metadata.measurements is not None:
        state = dict(zip(metadata.state_names, steps[-1].state, strict=True))
        for name, declaration in metadata.measurements["measure_declarations"].items():
            source = declaration["source"]
            sample = metadata.measurements["measures"][name]
            if sample is not None and "variable" in source and source["variable"] in state and sample != state[source["variable"]]:
                raise ValueError(f"Recording measure {name!r} disagrees with the final state of {source['variable']!r}")
    terms = [(term["id"], term["ledger"]) for term in steps[0].reward_inputs["terms"]]
    base_weight = steps[0].reward_inputs["novelty"]["base_weight"]
    for step in steps:
        if (step.events["world_id"], step.events["world_episode_seq"]) != (metadata.world_id, metadata.world_episode_seq):
            raise ValueError("Recording event identity disagrees with its episode")
        if step.reward_inputs["novelty"]["base_weight"] != base_weight:
            raise ValueError("Recording curiosity base weight changed in an episode")
        if [(term["id"], term["ledger"]) for term in step.reward_inputs["terms"]] != terms:
            raise ValueError("Recording reward term order changed in an episode")
        _validate_position_kind(step.position, substrate)
        for subject in (step.interaction["resolved"], step.interaction["interrupted"]):
            if subject is not None and subject not in layout:
                raise ValueError(f"Recording interaction refers to undeployed affordance {subject!r}")
    positions = [*start, *(step.position for step in steps), *layout.values()]
    if substrate["kind"] == "grid":
        sizes = substrate["sizes"]
        walls = {tuple(cell) for cell in substrate["blocked"]}
        if any(any(coordinate >= size for coordinate, size in zip(position, sizes)) for position in positions):
            raise ValueError("Recording position lies outside its arena")
        if any(position in walls for position in positions):
            raise ValueError("Recording position lies on a blocked cell")
    elif substrate["kind"] == "continuous":
        bounds = substrate["bounds"]
        if any(any(not low <= coordinate <= high for coordinate, (low, high) in zip(position, bounds)) for position in positions):
            raise ValueError("Recording position lies outside its arena")
    terminal = metadata.terminal_id is not None
    if any(step.done for step in steps[:-1]) or steps[-1].done != terminal or steps[-1].events["terminal_id"] != metadata.terminal_id:
        raise ValueError("Recording terminal flags disagree with completion")
    reconcile_recording_episode(data["metadata"], data["steps"])


@dataclass
class EpisodeEndMarker:
    """Sentinel value marking a queue episode boundary."""

    metadata: EpisodeMetadata
