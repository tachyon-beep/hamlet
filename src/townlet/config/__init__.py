"""DTO entrypoints for wrapped hierarchical declarations.

These are the declaration models used by the UniverseCompiler.

Philosophy:
    - All behavioral parameters must be explicitly specified.
    - No hidden defaults in the configuration pipeline.
    - Config packs are the single source of truth.
"""

from townlet.config.actions_config import ActionsConfig
from townlet.config.affordances_v2_config import AffordancesV2Config
from townlet.config.environment_config import EnvironmentConfig
from townlet.config.evaluation_config import EvaluationConfig
from townlet.config.experiment_config import ExperimentConfig
from townlet.config.learner_config import LearnerConfig
from townlet.config.level_config import LevelConfig
from townlet.config.run_config import RunConfig
from townlet.config.stratum_config import StratumConfig

# The 0.2.1 schema changes share one authored declaration contract.
CONFIG_SCHEMA_VERSION = "4.0.0"

__all__ = [
    "CONFIG_SCHEMA_VERSION",
    "ExperimentConfig",
    "StratumConfig",
    "EnvironmentConfig",
    "ActionsConfig",
    "AffordancesV2Config",
    "LevelConfig",
    "LearnerConfig",
    "RunConfig",
    "EvaluationConfig",
]
