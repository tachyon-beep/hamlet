"""DTO entrypoints for wrapped hierarchical declarations.

These are the declaration models used by the UniverseCompiler.

Philosophy:
    - All behavioral parameters must be explicitly specified.
    - No hidden defaults in the configuration pipeline.
    - Config packs are the single source of truth.
"""

from townlet.config.actions_config import ActionsConfig
from townlet.config.affordances_config import AffordancesConfig
from townlet.config.evaluation_config import EvaluationConfig
from townlet.config.experiment_config import ExperimentConfig
from townlet.config.groups_config import GroupsConfig
from townlet.config.learner_config import LearnerConfig
from townlet.config.level_config import LevelConfig
from townlet.config.run_config import RunConfig
from townlet.config.stratum_config import StratumConfig

# 7.0.0 requires `effects.execution_limits` in every pack with a command program.
# 8.0.0 requires `movement` in every pack with space.
# 9.0.0 drops `experiment.experiment_name` and refuses settings that had no effect: extra `sample` parameters,
# a `clamp` on `claim_if_free`, an active clock on a stratum that keeps no time, and `activation`, `dropout` or
# `layer_norm` on a `q` head or `flat_mlp` encoder with no hidden layers.
CONFIG_SCHEMA_VERSION = "9.0.0"

__all__ = [
    "CONFIG_SCHEMA_VERSION",
    "ExperimentConfig",
    "StratumConfig",
    "GroupsConfig",
    "ActionsConfig",
    "AffordancesConfig",
    "LevelConfig",
    "LearnerConfig",
    "RunConfig",
    "EvaluationConfig",
]
