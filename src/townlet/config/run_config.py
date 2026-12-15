"""Run identity and launch envelope. Only identity gates resume."""

from functools import lru_cache
from pathlib import PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from townlet.config.world_roster import WorldRosterDeclaration


@lru_cache(maxsize=16)
def _training_roster(worlds: int) -> WorldRosterDeclaration:
    """Share immutable rosters by count, including across levels and identity copies."""
    return WorldRosterDeclaration(tuple(f"w{lane}" for lane in range(worlds)))


class RunIdentityConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    seed: int = Field(ge=0)
    worlds: StrictInt = Field(gt=0)
    episodes: int = Field(gt=0)

    @property
    def world_roster(self) -> WorldRosterDeclaration:
        """The compiled training lanes. Only the count is authored and hashed."""
        return _training_roster(self.worlds)


class RecordingPeriodicCriterionConfig(BaseModel):
    """Record every episode whose id is a multiple of ``interval``.

    Enabling the recorder is the only switch: an enabled recorder always selects by its criterion.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    interval: StrictInt = Field(gt=0, description="Record episodes whose id is a multiple of this interval.")


class RecordingCriteriaConfig(BaseModel):
    """Episode selection criteria; ``periodic`` is the only criterion the recorder executes."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    periodic: RecordingPeriodicCriterionConfig = Field(description="Periodic episode selection.")


class RecordingConfig(BaseModel):
    """Optional episode recording configuration (telemetry / replay)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    enabled: bool = Field(description="Enable episode recording and replay export.")
    output_dir: str = Field(min_length=1, description="Relative output directory for recordings.")
    max_queue_size: int = Field(gt=0, description="Queue size for recording writer.")
    compression: Literal["lz4", "none"] = Field(description="Encoding for recorded MessagePack episodes.")
    criteria: RecordingCriteriaConfig | None = Field(description="Episode selection criteria; required when recording is enabled.")
    lane: StrictInt = Field(
        ge=0,
        description="The world of the batch whose episodes are recorded: its index in the run's world roster (< run.identity.worlds).",
    )

    @field_validator("output_dir")
    @classmethod
    def validate_output_dir(cls, value: str) -> str:
        """A plain relative path: dot-prefixed names are the engine's checkpoint staging namespace."""
        path = PurePosixPath(value)
        if path.is_absolute() or any(part in ("", ".", "..") or part.startswith(".") for part in value.split("/")):
            raise ValueError(
                f"run.envelope.recording.output_dir {value!r} must be a relative path of plain names "
                "(no absolute path, '..', or dot-prefixed component; those are reserved for checkpoint staging)"
            )
        return value

    @model_validator(mode="after")
    def validate_criteria_required_when_enabled(self) -> RecordingConfig:
        """An enabled recorder must declare how it selects episodes."""
        if self.enabled and self.criteria is None:
            raise ValueError(
                "run.envelope.recording.criteria is required when run.envelope.recording.enabled is true (declare criteria.periodic)."
            )
        return self


class RunEnvelopeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    checkpoint_interval: int = Field(gt=0)
    recording: RecordingConfig | None
    output_subdir: str

    @field_validator("output_subdir")
    @classmethod
    def validate_output_subdir(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("run.envelope.output_subdir must be a non-empty string")
        return normalized


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    identity: RunIdentityConfig
    envelope: RunEnvelopeConfig

    @model_validator(mode="after")
    def validate_recorded_lane_is_a_world(self) -> RunConfig:
        """The recorded lane names one of the run's worlds."""
        recording = self.envelope.recording
        if recording is not None and recording.lane >= self.identity.worlds:
            raise ValueError(
                f"run.envelope.recording.lane {recording.lane} is not a world of this run "
                f"(run.identity.worlds is {self.identity.worlds}; lanes are 0..{self.identity.worlds - 1})"
            )
        return self
