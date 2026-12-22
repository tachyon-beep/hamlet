"""Run identity and launch envelope. Only identity gates resume."""

from functools import lru_cache
from pathlib import PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from townlet.config.world_roster import WorldRosterDeclaration
from townlet.training.load_modes import is_reserved_checkpoint_name

# An unsigned seed must fit both Torch's generator and a MessagePack integer.
MAX_RUN_SEED = 2**64 - 1
# Step tensors and SQLite episode counters use signed 64-bit integers.
MAX_RUN_COUNT = 2**63 - 1


def training_world_id(lane: int) -> str:
    return f"w{lane}"


@lru_cache(maxsize=16)
def _training_roster(worlds: int) -> WorldRosterDeclaration:
    """Share immutable rosters by count, including across levels and identity copies."""
    return WorldRosterDeclaration(tuple(training_world_id(lane) for lane in range(worlds)))


class RunIdentityConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    seed: StrictInt = Field(ge=0, le=MAX_RUN_SEED)
    worlds: StrictInt = Field(gt=0, le=MAX_RUN_COUNT)
    episodes: StrictInt = Field(gt=0, le=MAX_RUN_COUNT)

    def contains_world(self, world_id: str) -> bool:
        """Check held-out names exactly without first allocating every training lane."""
        number = world_id.removeprefix("w")
        if len(number) > len(str(self.worlds)) or not number.isascii() or not number.isdecimal():
            return False
        lane = int(number)
        return lane < self.worlds and world_id == training_world_id(lane)

    @property
    def world_roster(self) -> WorldRosterDeclaration:
        """The compiled training lanes. Only the count is authored and hashed."""
        return _training_roster(self.worlds)


class RecordingPeriodicCriterionConfig(BaseModel):
    """Record every episode whose id is a multiple of the declared interval."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    interval: StrictInt = Field(gt=0, description="Record episodes whose id is a multiple of this interval.")


class RecordingCriteriaConfig(BaseModel):
    """Episode selection criteria; ``periodic`` is the only criterion the recorder executes."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    periodic: RecordingPeriodicCriterionConfig = Field(description="Periodic episode selection.")


class RecordingConfig(BaseModel):
    """Optional episode recording configuration (telemetry / replay)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    output_dir: str = Field(min_length=1, description="Relative output directory for recordings.")
    max_queue_size: StrictInt = Field(gt=0, description="Queue size for recording writer.")
    compression: Literal["lz4", "none"] = Field(description="Encoding for recorded MessagePack episodes.")
    criteria: RecordingCriteriaConfig = Field(description="Episode selection criteria.")
    lane: StrictInt = Field(
        ge=0,
        description="The world of the batch whose episodes are recorded: its index in the run's world roster (< run.identity.worlds).",
    )

    @field_validator("output_dir")
    @classmethod
    def validate_output_dir(cls, value: str) -> str:
        """Keep recordings clear of checkpoint staging, publications and digests."""
        path = PurePosixPath(value)
        if path.is_absolute() or any(part in ("", ".", "..") or part.startswith(".") for part in value.split("/")):
            raise ValueError(
                f"run.envelope.recording.output_dir {value!r} must be a relative path of plain names "
                "(no absolute path, '..', or dot-prefixed component; those are reserved for checkpoint staging)"
            )
        if is_reserved_checkpoint_name(path.parts[0]):
            raise ValueError(f"run.envelope.recording.output_dir {value!r} uses a name reserved for the checkpoint writer")
        return value

    def validate_lane(self, worlds: int) -> None:
        """Use the roster of the launch or saved boundary that owns this recording."""
        if self.lane >= worlds:
            raise ValueError(
                f"run.envelope.recording.lane {self.lane} is not a world of this run "
                f"(run.identity.worlds is {worlds}; lanes are 0..{worlds - 1})"
            )


class RunEnvelopeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    checkpoint_interval: StrictInt = Field(gt=0)
    recording: RecordingConfig | None = Field(description="Declare the recording sink and selection, or null to disable recording.")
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
        if recording is not None:
            recording.validate_lane(self.identity.worlds)
        return self
