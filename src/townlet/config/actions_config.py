"""Actions-level configuration DTO.

PARSE-TIME DTO: This module validates the shared actions.yaml during compilation.
For runtime action configuration used by the environment, see:
    townlet.environment.action_config

This module defines the Pydantic DTO for actions.yaml files in the v2.1
configuration system. An actions config defines substrate actions, custom
actions, and action label presets.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from townlet.config.effects_config import CommandConfig
from townlet.vfs.schema import WriteSpec

_AFFORDANCE_ROW_COMPOSITIONS = {"claim_if_free", "capacity_claim"}


class StrictBaseModel(BaseModel):
    """Base model that forbids extra fields (pydantic v2 style)."""

    model_config = ConfigDict(extra="forbid")


class CustomActionConfig(StrictBaseModel):
    """Custom action definition."""

    # The runtime `ActionConfig` (environment/action_config.py) requires a nonempty name;
    # the authoring DTO enforces the same, so an empty name refuses at parse, not at env build.
    name: str = Field(..., min_length=1, description="Action name (e.g., 'REST', 'MEDITATE')")
    description: str = Field(..., description="Human-readable description", json_schema_extra={"identity": False})
    when: str = Field(min_length=1, description="Boolean legality expression in the acting agent's world. Use 'true' to always allow.")
    source_affordance: str | None = Field(
        default=None,
        description=(
            "Affordance this action's occupancy writes target. Claim writes resolve to that "
            "affordance's registry row. None means the action binds no affordance."
        ),
    )
    writes: list[WriteSpec] = Field(
        default_factory=list,
        description="VFS transition writes this action performs, scheduled by each write's phase.",
    )
    commands: list[CommandConfig] = Field(
        ...,
        description=(
            "Command list this action runs in the movement engine step, in each world where it "
            "acted, committed as one unit before its writes. `[]` runs none."
        ),
    )

    @model_validator(mode="after")
    def validate_claim_writes_have_source_affordance(self) -> CustomActionConfig:
        """claim_if_free/capacity_claim target an affordance row; without a bound
        affordance the write would silently fall back to non-affordance claim
        semantics — reject at parse instead."""
        for write in self.writes:
            if write.composition in _AFFORDANCE_ROW_COMPOSITIONS and self.source_affordance is None:
                raise ValueError(
                    f"Action '{self.name}' write '{write.telemetry_label}' uses composition "
                    f"'{write.composition}' but the action declares no source_affordance.\n"
                    "  Action: add source_affordance: <affordance name> to the custom action."
                )
        return self


class ActionLabelsConfig(StrictBaseModel):
    """Action label preset configuration."""

    preset: Literal["gaming", "6dof", "cardinal", "math"] = Field(..., description="Label preset for action names")


class ActionsConfigRoot(StrictBaseModel):
    """Root structure for actions.yaml file."""

    version: Literal["1.0"] = Field(..., description="Config schema version")
    custom_actions: list[CustomActionConfig] = Field(
        ..., description="Custom action definitions", json_schema_extra={"identity_named_members": "name"}
    )
    labels: ActionLabelsConfig = Field(..., description="Action label configuration", json_schema_extra={"identity": False})


class ActionsConfig(StrictBaseModel):
    """Top-level actions configuration.

    This DTO wraps the 'actions' key from actions.yaml.
    """

    actions: ActionsConfigRoot = Field(..., description="Actions configuration")
