"""Required current-format recording DTOs and canonical eligible reward ledgers."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Annotated, cast, get_args

import numpy as np
from pydantic import Field, TypeAdapter

from townlet.config.stratum_config import FLOAT32_MAX
from townlet.config.terminals_config import TerminalOutcome
from townlet.environment.reward_ledger import accumulate, derive_composition, require_composition
from townlet.substrate.description import SubstrateDescription
from townlet.training.episode import CompletionReason, require_terminal_ending

RecordedPosition = tuple[int | float, ...]

RECORDING_FORMAT_VERSION = 7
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
    *, total: object, extrinsic: object, intrinsic: object, shaping: object, composition: object
) -> dict[str, float]:
    values = {
        "reward": finite_recording_reward(total),
        "extrinsic_reward": finite_recording_reward(extrinsic),
        "intrinsic_reward": finite_recording_reward(intrinsic),
        "shaping_reward": finite_recording_reward(shaping),
        "composition_reward": finite_recording_reward(composition),
    }
    # Compare the original residual. Converting a stored integer to float
    # first could round an inexact value onto the expected residual.
    require_composition(
        values["reward"], values["extrinsic_reward"], values["intrinsic_reward"], values["shaping_reward"], cast(float, composition)
    )
    return values


def _count(value: object, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"Recording {name} must be a nonnegative integer")


def _position(value: object) -> RecordedPosition:
    if not isinstance(value, (tuple, list)):
        raise ValueError("Recording position must be a coordinate sequence")
    for coordinate in value:
        if type(coordinate) is int and coordinate >= 0:
            continue
        if type(coordinate) is float and abs(coordinate) <= FLOAT32_MAX and float(np.float32(coordinate)) == coordinate:
            continue
        raise ValueError("Recording coordinates must be nonnegative integers or finite float32 values")
    return tuple(value)


def _validate_position_kind(position: RecordedPosition, substrate: SubstrateDescription) -> None:
    if len(position) != substrate["rank"]:
        raise ValueError("Recording positions and arena rank disagree")
    coordinate_type = float if substrate["kind"] == "continuous" else int
    if any(type(coordinate) is not coordinate_type for coordinate in position):
        raise ValueError(f"Recording {substrate['kind']} coordinates must be {coordinate_type.__name__} values")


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


@dataclass(frozen=True, slots=True)
class RecordedStep:
    """One entry-eligible transition with canonical total and composed contributors."""

    step: int
    position: RecordedPosition
    state: tuple[float, ...]  # The agent state roster (stored agent scalars), in state_names order.
    action: int
    reward: float
    extrinsic_reward: float
    intrinsic_reward: float  # Effective DAC contributor, already weighted and modulated.
    shaping_reward: float
    composition_reward: float
    done: bool  # Actual MDP terminal flag; caller truncation does not fabricate it.
    q_values: tuple[float, ...] | None
    epsilon: float | None = None
    action_masks: tuple[bool, ...] | None = None
    time_of_day: int | None = None
    interaction_progress: float | None = None

    def __post_init__(self) -> None:
        _count(self.step, "step")
        _count(self.action, "action")
        _position(self.position)
        if not isinstance(self.state, (tuple, list)) or not self.state:
            raise ValueError("Recording state must be a nonempty sequence")
        for value in self.state:
            finite_recording_reward(value)
        if type(self.done) is not bool:
            raise ValueError("Recording done must be bool")
        build_recording_reward_payload(
            total=self.reward,
            extrinsic=self.extrinsic_reward,
            intrinsic=self.intrinsic_reward,
            shaping=self.shaping_reward,
            composition=self.composition_reward,
        )
        if self.q_values is not None:
            if not isinstance(self.q_values, (tuple, list)):
                raise ValueError("Recording Q-values must be a sequence")
            for value in self.q_values:
                finite_recording_reward(value)
        if self.action_masks is not None and (
            not isinstance(self.action_masks, (tuple, list)) or any(type(value) is not bool for value in self.action_masks)
        ):
            raise ValueError("Recording action masks must contain bools")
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
    survival_steps: int
    completion_reason: CompletionReason
    terminal_id: str | None
    terminal_outcome: TerminalOutcome | None
    total_reward: float
    extrinsic_reward: float
    intrinsic_reward: float
    shaping_reward: float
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
    affordance_visits: dict[str, int]
    custom_action_uses: dict[str, int]

    def __post_init__(self) -> None:
        _count(self.episode_id, "episode id")
        _count(self.survival_steps, "survival steps")
        if self.survival_steps == 0:
            raise ValueError("A recording requires eligible frames")
        _count(self.curriculum_stage, "curriculum stage")
        if type(self.completion_reason) is not str or self.completion_reason not in get_args(CompletionReason):
            raise ValueError("Unsupported recording completion reason")
        require_terminal_ending(self.completion_reason, self.terminal_id, self.terminal_outcome)
        require_composition(self.total_reward, self.extrinsic_reward, self.intrinsic_reward, self.shaping_reward, self.composition_reward)
        for value in (self.epsilon, self.intrinsic_weight, self.timestamp):
            finite_recording_reward(value)
        layout = validate_affordance_layout(self.affordance_layout)
        if (
            not isinstance(self.state_names, (list, tuple))
            or not self.state_names
            or any(type(name) is not str or not name for name in self.state_names)
            or len(set(self.state_names)) != len(self.state_names)
        ):
            raise ValueError("Recording state names must be a nonempty sequence of distinct names")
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
    for key in ("state", "q_values", "action_masks"):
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
    }
    frames = [
        build_recording_reward_payload(
            total=row["reward"],
            extrinsic=row["extrinsic_reward"],
            intrinsic=row["intrinsic_reward"],
            shaping=row["shaping_reward"],
            composition=row["composition_reward"],
        )
        for row in steps
    ]
    expected = {metadata_key: accumulate(frame[frame_key] for frame in frames) for frame_key, metadata_key in frame_to_metadata.items()}
    expected["composition_reward"] = derive_composition(
        expected["total_reward"], expected["extrinsic_reward"], expected["intrinsic_reward"], expected["shaping_reward"]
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
    if set(data) != {"version", "metadata", "steps", "affordances"}:
        raise ValueError("Unsupported recording payload fields")
    metadata = deserialize_metadata(data["metadata"])
    if metadata.episode_id != expected_episode_id:
        raise ValueError("Recording episode identity mismatch")
    if not isinstance(data["steps"], list) or len(data["steps"]) != metadata.survival_steps:
        raise ValueError("Recording frame count must equal eligible survival")
    steps = [deserialize_step(row) for row in data["steps"]]
    substrate = metadata.substrate
    layout = validate_affordance_layout(data["affordances"])
    for position in layout.values():
        _validate_position_kind(position, substrate)
    if layout != metadata.affordance_layout:
        raise ValueError("Recording affordance layouts disagree")
    rank = len(steps[0].position)
    if any(len(step.position) != rank or step.step != index for index, step in enumerate(steps)):
        raise ValueError("Recording frame indices or position dimensions disagree")
    if any(len(position) != rank for position in layout.values()):
        raise ValueError("Recording frame and affordance position dimensions disagree")
    if any(len(step.state) != len(metadata.state_names) for step in steps):
        raise ValueError("Recording frame state width differs from its state names")
    for step in steps:
        _validate_position_kind(step.position, substrate)
    if substrate["kind"] == "grid":
        sizes = substrate["sizes"]
        walls = {tuple(cell) for cell in substrate["blocked"]}
        positions = [step.position for step in steps] + list(layout.values())
        if any(any(coordinate >= size for coordinate, size in zip(position, sizes)) for position in positions):
            raise ValueError("Recording position lies outside its arena")
        if any(position in walls for position in positions):
            raise ValueError("Recording position lies on a blocked cell")
    elif substrate["kind"] == "continuous":
        # Positions are float32 storage, clamped to the float32 rounding of each declared bound.
        bounds = [(float(np.float32(low)), float(np.float32(high))) for low, high in substrate["bounds"]]
        positions = [step.position for step in steps] + list(layout.values())
        if any(any(not low <= coordinate <= high for coordinate, (low, high) in zip(position, bounds)) for position in positions):
            raise ValueError("Recording position lies outside its arena")
    terminal = metadata.terminal_id is not None
    if any(step.done for step in steps[:-1]) or steps[-1].done != terminal:
        raise ValueError("Recording terminal flags disagree with completion")
    reconcile_recording_episode(data["metadata"], data["steps"])


@dataclass
class EpisodeEndMarker:
    """Sentinel value marking a queue episode boundary."""

    metadata: EpisodeMetadata
