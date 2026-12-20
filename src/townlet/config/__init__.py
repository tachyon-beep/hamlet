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

# Split ordered lists declare their precedence. Run counts and seeds are strict.
CONFIG_SCHEMA_VERSION = "5.1.0"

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
