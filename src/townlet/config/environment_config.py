"""Environment-level configuration DTO.

This module defines the Pydantic DTO for environment.yaml files in the v2.1
configuration system. An environment declares the pack's affordance name registry.
A meter is a variable: it is declared in the pack's ``variables`` with ``bounds``.
"""

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AffordanceDefinition(BaseModel):
    """Global affordance registry entry (environment.yaml).

    Declares the canonical affordance name. Curriculum-level parameters (costs,
    effects, deployment) are defined in levels/*/affordances.yaml using
    AffordanceParamConfig.
    """

    name: str = Field(..., description="Affordance name (e.g., 'EAT', 'SLEEP')")

    model_config = ConfigDict(extra="forbid")


class EnvironmentConfigRoot(BaseModel):
    """Root structure for environment.yaml file."""

    version: Literal["1.0"] = Field(..., description="Config schema version")
    affordances: list[AffordanceDefinition] = Field(..., description="Affordance definitions")

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def refuse_meters(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and "meters" in data:
            raise ValueError(
                "environment.meters is deleted: a meter is a variable. Declare each one in the pack's variables as an "
                "agent-scope scalar with bounds: [low, high], its initial_value and its normalization (the old range_type), "
                "exposed_to: [agent]; its rates and cascades are rules, and its lethal bounds are terminals."
            )
        return data


class EnvironmentConfig(BaseModel):
    """Top-level environment configuration.

    This DTO wraps the 'environment' key from environment.yaml.
    """

    environment: EnvironmentConfigRoot = Field(..., description="Environment configuration")

    model_config = ConfigDict(extra="forbid")
