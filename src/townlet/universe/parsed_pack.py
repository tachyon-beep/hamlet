"""Typed compiler views over the registry's parsed declarations."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

from townlet.config.actions_config import ActionsConfig
from townlet.config.affordances_config import AffordancesConfig
from townlet.config.brain_config import BrainConfig
from townlet.config.drive_config import DriveConfig
from townlet.config.evaluation_config import EvaluationConfig, EvaluationWorlds
from townlet.config.experiment_config import ExperimentConfig
from townlet.config.items_config import ItemsAppearanceConfig, ItemsCatalogConfig
from townlet.config.learner_config import LearnerConfig
from townlet.config.level_config import LevelConfig
from townlet.config.presentation_config import PresentationConfig
from townlet.config.rules_config import RulesConfig
from townlet.config.run_config import RunConfig
from townlet.config.stratum_config import StratumConfig
from townlet.config.terminals_config import TerminalsConfig
from townlet.config.variables_config import VariablesConfig
from townlet.universe.declarations import DeclarationStore
from townlet.universe.families import (
    LEVEL_ARENA,
    LEVEL_CANDIDATE,
    LEVEL_MEASURES,
    LEVEL_MOVEMENT,
    LEVEL_PRACTICE,
    PACK_EFFECTS,
    PACK_FUNCTIONS,
    PACK_GROUPS,
    CustomActionLabels,
    FamilyValues,
    OptionalConfig,
    RequiredConfig,
    lowered_items,
    lowered_variables,
    scope_values,
    typed_decl,
)
from townlet.universe.source_map import SourceMap

if TYPE_CHECKING:
    from townlet.vfs.functions import FunctionLibrary


@dataclass(frozen=True)
class ParsedLevel:
    """The effective level declarations, retaining authored brain replacement separately from its pack baseline."""

    name: str
    family_values: FamilyValues
    settings: LevelConfig
    arena = LEVEL_ARENA
    affordances = RequiredConfig("affordances", AffordancesConfig)
    rules = OptionalConfig("rules", RulesConfig)
    movement = LEVEL_MOVEMENT
    terminals = OptionalConfig("terminals", TerminalsConfig)
    drive = RequiredConfig("drive", DriveConfig)
    learner = RequiredConfig("learner", LearnerConfig)
    run = RequiredConfig("run", RunConfig)
    evaluation = RequiredConfig("evaluation", EvaluationConfig)
    measures = LEVEL_MEASURES
    practice = LEVEL_PRACTICE
    candidate = LEVEL_CANDIDATE
    brain = OptionalConfig("brain", BrainConfig)
    items_appearance = OptionalConfig("items_appearance", ItemsAppearanceConfig)


@dataclass(frozen=True)
class ParsedPack:
    """A parsed pack. Run-time projections do not determine its declaration roster."""

    family_values: FamilyValues
    levels: dict[str, ParsedLevel]
    experiment_dir: Path
    source_map: SourceMap
    experiment = RequiredConfig("experiment", ExperimentConfig)
    evaluation_worlds = RequiredConfig("evaluation_worlds", EvaluationWorlds)
    stratum = RequiredConfig("stratum", StratumConfig)
    groups = PACK_GROUPS
    actions = RequiredConfig("actions", ActionsConfig)
    brain = OptionalConfig("brain", BrainConfig)

    @cached_property
    def variables(self) -> VariablesConfig:
        return lowered_variables(self.family_values)

    effects = PACK_EFFECTS
    functions = PACK_FUNCTIONS

    @cached_property
    def function_library(self) -> FunctionLibrary | None:
        """What each call to a declared function means. Its problems are reported before any expression is checked."""
        from townlet.universe.compilers.functions import pack_functions

        return pack_functions(self.family_values, self.source_map, self.experiment_dir)

    presentation = OptionalConfig("presentation", PresentationConfig)
    _labels = OptionalConfig("action_labels", CustomActionLabels)

    @cached_property
    def items(self) -> ItemsCatalogConfig | None:
        return lowered_items(self.family_values)

    @property
    def action_label_overrides(self) -> dict[int, str] | None:
        return self._labels.custom if self._labels is not None else None

    def brain_for_level(self, level: ParsedLevel) -> BrainConfig:
        brain = self.brain if level.brain is None else level.brain
        assert brain is not None  # Declaration admission requires an effective brain.
        return brain

    @classmethod
    def from_experiment_dir(cls, experiment_dir: Path) -> ParsedPack:
        return cls.from_declarations(DeclarationStore.discover(experiment_dir))

    @classmethod
    def from_declarations(cls, store: DeclarationStore) -> ParsedPack:
        parsed, lowered = store.load()
        return cls(
            family_values=scope_values(parsed, None),
            levels={
                name: ParsedLevel(name, scope_values(parsed, name), typed_decl(lowered[name, "level"], LevelConfig).value)
                for name in store.level_names
            },
            experiment_dir=store.experiment_dir,
            source_map=store.source_map,
        )
