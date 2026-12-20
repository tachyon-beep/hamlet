"""Read YAML documents in tests that exercise individual DTOs, without pack compilation."""

import shutil
from pathlib import Path

import yaml

from townlet.config.arena_config import ArenaConfig
from townlet.config.evaluation_config import EvaluationConfig
from townlet.config.learner_config import LearnerConfig
from townlet.config.run_config import RunConfig


def yaml_document(path: str | Path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def level_document_path(level: Path, filename: str) -> Path:
    """Find the conventional file in a shipped test fixture, including pack defaults."""
    local = level / filename
    return local if local.exists() else level.parent.parent / filename


def editable_level_document_path(level: Path, filename: str) -> Path:
    """Materialize a whole replacement when a temporary pack inherits this declaration."""
    local = level / filename
    if not local.exists():
        shutil.copyfile(level_document_path(level, filename), local)
    return local


def geometry_only_arena(**geometry) -> ArenaConfig:
    """An empty arena for tests of substrate geometry in isolation."""
    if "axes" in geometry:
        geometry.setdefault("blocked", [])
        geometry.setdefault("structure_disclosure", "whole_region")
        geometry.setdefault("max_structure_regions", len(geometry["blocked"]))
    return ArenaConfig.model_validate(
        {
            "arena": {
                **geometry,
                "zones": {},
                "placement": {"resample": "every_episode", "affordances": {}},
                "spawn": {"type": "random", "zone": None, "avoid_affordances": False},
            }
        }
    )


def learner_dto(level: Path) -> LearnerConfig:
    return LearnerConfig.model_validate(yaml_document(level_document_path(level, "learner.yaml"))["learner"])


def run_dto(level: Path) -> RunConfig:
    return RunConfig.model_validate(yaml_document(level / "run.yaml")["run"])


def evaluation_dto(level: Path) -> EvaluationConfig:
    return EvaluationConfig.model_validate(yaml_document(level_document_path(level, "evaluation.yaml"))["evaluation"])
