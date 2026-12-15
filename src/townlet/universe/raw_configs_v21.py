"""Typed compiler views over the registry's parsed declarations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from townlet.config.actions_config import ActionsConfig
from townlet.config.affordances_v2_config import AffordancesV2Config
from townlet.config.arena_config import ArenaConfig
from townlet.config.brain_config import BrainConfig
from townlet.config.drive_config import DriveConfig
from townlet.config.effects_config import EffectsConfig
from townlet.config.environment_config import EnvironmentConfig
from townlet.config.evaluation_config import EvaluationConfig, EvaluationWorlds
from townlet.config.experiment_config import ExperimentConfig
from townlet.config.items_config import ItemsAppearanceConfig, ItemsCatalogConfig
from townlet.config.learner_config import LearnerConfig
from townlet.config.level_config import LevelConfig
from townlet.config.measures_config import MeasuresConfig
from townlet.config.presentation_config import PresentationConfig
from townlet.config.rules_config import RulesConfig
from townlet.config.run_config import RunConfig
from townlet.config.stratum_config import StratumConfig
from townlet.config.terminals_config import TerminalsConfig
from townlet.config.variables_config import VariablesConfig
from townlet.universe.declarations import DeclarationStore
from townlet.universe.families import CustomActionLabels, FamilyValues, OptionalConfig, RequiredConfig, scope_values, typed_decl
from townlet.universe.source_map import SourceMap


@dataclass(frozen=True)
class RawLevel:
    """The effective level declarations, retaining authored brain replacement separately from its pack baseline."""

    name: str
    family_values: FamilyValues
    settings: LevelConfig
    arena = OptionalConfig("arena", ArenaConfig)
    affordances = RequiredConfig("affordances", AffordancesV2Config)
    rules = OptionalConfig("rules", RulesConfig)
    terminals = OptionalConfig("terminals", TerminalsConfig)
    drive = RequiredConfig("drive", DriveConfig)
    learner = RequiredConfig("learner", LearnerConfig)
    run = RequiredConfig("run", RunConfig)
    evaluation = RequiredConfig("evaluation", EvaluationConfig)
    measures = OptionalConfig("measures", MeasuresConfig)
    brain = OptionalConfig("brain", BrainConfig)
    items_appearance = OptionalConfig("items_appearance", ItemsAppearanceConfig)

    @property
    def level_dir(self) -> str:
        return self.name


@dataclass(frozen=True)
class RawConfigsV21:
    """A parsed pack. Run-time projections do not determine its declaration roster."""

    family_values: FamilyValues
    levels: dict[str, RawLevel]
    experiment_dir: Path
    source_map: SourceMap
    experiment = RequiredConfig("experiment", ExperimentConfig)
    evaluation_worlds = RequiredConfig("evaluation_worlds", EvaluationWorlds)
    stratum = RequiredConfig("stratum", StratumConfig)
    environment = RequiredConfig("environment", EnvironmentConfig)
    actions = RequiredConfig("actions", ActionsConfig)
    brain = OptionalConfig("brain", BrainConfig)
    variables = RequiredConfig("variables", VariablesConfig)
    effects = OptionalConfig("effects", EffectsConfig)
    presentation = OptionalConfig("presentation", PresentationConfig)
    _items = OptionalConfig("items", ItemsCatalogConfig)
    _labels = OptionalConfig("action_labels", CustomActionLabels)

    @property
    def items(self) -> ItemsCatalogConfig | None:
        items = self._items
        if items is None or not items.has_arena:
            return None
        return items

    @property
    def action_label_overrides(self) -> dict[int, str] | None:
        return self._labels.custom if self._labels is not None else None

    def brain_for_level(self, level: RawLevel) -> BrainConfig:
        brain = self.brain if level.brain is None else level.brain
        assert brain is not None  # Declaration admission requires an effective brain.
        return brain

    @classmethod
    def from_experiment_dir(cls, experiment_dir: Path) -> RawConfigsV21:
        return cls.from_declarations(DeclarationStore.discover(experiment_dir))

    @classmethod
    def from_declarations(cls, store: DeclarationStore) -> RawConfigsV21:
        parsed, lowered = store.load()
        return cls(
            family_values=scope_values(parsed, None),
            levels={
                name: RawLevel(name, scope_values(parsed, name), typed_decl(lowered[name, "level"], LevelConfig).value)
                for name in store.level_names
            },
            experiment_dir=store.experiment_dir,
            source_map=store.source_map,
        )
