"""DTO entrypoints for wrapped hierarchical declarations.

These are the declaration models used by the UniverseCompiler.

Philosophy:
    - All behavioral parameters must be explicitly specified.
    - No hidden defaults in the configuration pipeline.
    - Config packs are the single source of truth.
"""

from townlet.config.actions_config import ActionsConfig
from townlet.config.affordances_v2_config import AffordancesV2Config
from townlet.config.bars_v2_config import BarsV2Config
from townlet.config.curriculum_config import CurriculumConfig
from townlet.config.environment_config import EnvironmentConfig
from townlet.config.evaluation_config import EvaluationConfig
from townlet.config.experiment_config import ExperimentConfig
from townlet.config.learner_config import LearnerConfig
from townlet.config.run_config import RunConfig
from townlet.config.stratum_config import StratumConfig

# Version of the authored declaration contract.
CONFIG_SCHEMA_VERSION = "3.0.0"

__all__ = [
    "CONFIG_SCHEMA_VERSION",
    "ExperimentConfig",
    "StratumConfig",
    "EnvironmentConfig",
    "ActionsConfig",
    "BarsV2Config",
    "AffordancesV2Config",
    "CurriculumConfig",
    "LearnerConfig",
    "RunConfig",
    "EvaluationConfig",
]
