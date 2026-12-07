"""Shared helpers for building temporary config packs in tests."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import yaml

from tests.test_townlet._fixtures.declaration_docs import editable_level_document_path, level_document_path
from tests.test_townlet.unit.config.fixtures import CONFIGS_DIR

# Experiment/root-level files for the v2.1 test pack skeleton.
TOP_LEVEL_FILES = [
    "experiment.yaml",
    "stratum.yaml",
    "environment.yaml",
    "actions.yaml",
    "brain.yaml",
    "effects.yaml",
    "variables.yaml",
    "items.yaml",
]

# Level-local files (curriculum-level configs).
LEVEL_FILES = [
    "arena.yaml",
    "bars.yaml",
    "affordances.yaml",
    "curriculum.yaml",
    "drive.yaml",
    "learner.yaml",
    "run.yaml",
    "evaluation.yaml",
]
LEVEL_CONTROL_FAMILIES = ("learner", "run", "evaluation", "curriculum")

# Source skeletons: v2.1 test experiment + level template.
EXPERIMENT_SRC = CONFIGS_DIR / "test" / "model_config"
LEVEL_TEMPLATE_SRC = CONFIGS_DIR / "test" / "model_config" / "levels" / "L0_test"

TEMPLATE_CURIOSITY_SCOPE = "per_world"

# Single-level test packs use this level name (matches experiment.yaml in the skeleton).
PRIMARY_LEVEL_NAME = "L0_test"


def _copy_top_level_files(dest_dir: Path) -> None:
    """Copy experiment-level YAMLs into the destination config directory."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for filename in TOP_LEVEL_FILES:
        src = EXPERIMENT_SRC / filename
        if not src.exists():
            raise FileNotFoundError(f"Required test config file '{filename}' missing in {EXPERIMENT_SRC}")
        shutil.copy(src, dest_dir / filename)


def _copy_level_support_files(level_dir: Path) -> None:
    """Copy the level's authored declarations."""
    level_dir.mkdir(parents=True, exist_ok=True)
    for filename in LEVEL_FILES:
        src = LEVEL_TEMPLATE_SRC / filename
        if not src.exists():
            raise FileNotFoundError(f"Required level file '{filename}' missing in {LEVEL_TEMPLATE_SRC}")
        shutil.copy(src, level_dir / filename)
    # Built packs run the curiosity scope every shipped level declares; the skeleton level declares `shared`.
    drive_path = level_dir / "drive.yaml"
    drive = yaml.safe_load(drive_path.read_text())
    drive["drive"]["intrinsic"]["scope"] = TEMPLATE_CURIOSITY_SCOPE
    drive_path.write_text(yaml.safe_dump(drive, sort_keys=False))


def read_level_documents(level_dir: Path) -> dict:
    """Load each level control under its actual authoring family name."""
    return {
        family: yaml.safe_load(level_document_path(level_dir, f"{family}.yaml").read_text())[family] for family in LEVEL_CONTROL_FAMILIES
    }


def write_level_documents(level_dir: Path, documents: dict) -> None:
    """Write updated level controls to their own declaration files."""
    unknown = documents.keys() - set(LEVEL_CONTROL_FAMILIES)
    if unknown:
        raise ValueError(f"Unknown level control families: {sorted(unknown)}")
    for family, payload in documents.items():
        (level_dir / f"{family}.yaml").write_text(yaml.safe_dump({family: payload}, sort_keys=False))


def _get_primary_level_dir(config_dir: Path) -> Path:
    """Resolve the primary level directory of a pack built by ``prepare_config_dir``."""
    return config_dir / "levels" / PRIMARY_LEVEL_NAME


def prepare_config_dir(tmp_path: Path, modifier: Callable[[dict], None] | None = None, name: str = "config") -> Path:
    """Prepare a config pack with an optional callback over the level control families."""
    config_dir = tmp_path / name
    config_dir.mkdir()

    _copy_top_level_files(config_dir)

    level_dir = config_dir / "levels" / PRIMARY_LEVEL_NAME
    _copy_level_support_files(level_dir)

    if modifier is not None:
        mutate_level_documents(level_dir, modifier)

    return config_dir


def mutate_level_documents(level_dir: Path, mutator: Callable[[dict], None]) -> None:
    """Edit the level's native declaration payloads in one test callback."""
    documents = read_level_documents(level_dir)
    mutator(documents)
    write_level_documents(level_dir, documents)


def mutate_brain_yaml(config_dir: Path, mutator: Callable[[dict], None]) -> None:
    """Load brain.yaml, apply mutator, and write back."""
    brain_yaml = config_dir / "brain.yaml"
    data = yaml.safe_load(brain_yaml.read_text())["brain"]
    mutator(data)
    with open(brain_yaml, "w") as handle:
        yaml.safe_dump({"brain": data}, handle, sort_keys=False)


def mutate_stratum_yaml(config_dir: Path, mutator: Callable[[dict], None]) -> None:
    """Load stratum.yaml, apply mutator, and write back."""
    stratum_yaml = config_dir / "stratum.yaml"
    data = yaml.safe_load(stratum_yaml.read_text())
    mutator(data)
    with open(stratum_yaml, "w") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def mutate_curriculum_yaml(config_dir: Path, mutator: Callable[[dict], None]) -> None:
    """Load the primary level's curriculum.yaml, apply mutator, and write back."""
    level_dir = _get_primary_level_dir(config_dir)
    curriculum_yaml = level_dir / "curriculum.yaml"
    data = yaml.safe_load(curriculum_yaml.read_text())
    mutator(data)
    with open(curriculum_yaml, "w") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def mutate_arena_yaml(level_dir: Path, mutator: Callable[[dict], None]) -> None:
    path = editable_level_document_path(level_dir, "arena.yaml")
    document = yaml.safe_load(path.read_text())
    mutator(document["arena"])
    path.write_text(yaml.safe_dump(document, sort_keys=False))


def use_fixed_survival_arena(level_dir: Path) -> None:
    """Install the fixed survival map for tests that exercise a fixed spawn regime."""
    cells = {
        "EAT": [2, 2],
        "SLEEP": [0, 0],
        "WORK": [4, 4],
        "SHOWER": [1, 1],
        "EXERCISE": [6, 6],
        "SOCIALIZE": [3, 3],
        "MEDITATE": [2, 6],
        "DRINK_WATER": [2, 2],
        "BRUSH_TEETH": [1, 1],
        "LAUNDRY": [5, 1],
        "COOK": [2, 2],
        "CLEAN_HOUSE": [4, 2],
        "ENTERTAINMENT": [6, 2],
        "DOCTOR": [7, 4],
    }

    def set_fixed(arena):
        placements = arena["placement"]["affordances"]
        for name in placements:
            placements[name] = {"type": "fixed", "at": cells[name]}
        arena["spawn"]["avoid_affordances"] = False

    mutate_arena_yaml(level_dir, set_fixed)


def mutate_drive_yaml(config_dir: Path, mutator: Callable[[dict], None]) -> None:
    """Load the primary level's drive.yaml, apply mutator, and write back."""
    level_dir = _get_primary_level_dir(config_dir)
    drive_yaml = level_dir / "drive.yaml"
    data = yaml.safe_load(drive_yaml.read_text())
    mutator(data)
    with open(drive_yaml, "w") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def copy_config_pack(src_dir: Path, tmp_path: Path, name: str = "pack") -> Path:
    """Copy a whole shipped config pack into tmp_path so a test can mutate it.

    The other helpers here build a synthetic single-level pack from the
    `configs/test/model_config` skeleton. Some behaviour is only reachable in a
    real multi-level pack (temporal mechanics live in L3), so those tests copy
    the shipped pack and re-parameterize it rather than reconstructing one.
    """
    dest = tmp_path / name
    shutil.copytree(src_dir, dest)
    return dest


def mutate_affordances_yaml(
    config_dir: Path,
    mutator: Callable[[dict], None],
    *,
    level_name: str | None = None,
) -> None:
    """Load a level's affordances.yaml, apply mutator, and write back.

    `level_name` selects the level in a multi-level pack; it defaults to the
    primary level, matching the other mutators. Note that the affordance
    *vocabulary* is cross-validated against environment.yaml — the compiler
    rejects an added or renamed affordance with AFFORDANCE_VOCAB_MISMATCH — so
    a mutator may change an affordance's parameters but must not change the set
    of names.
    """
    level_dir = (config_dir / "levels" / level_name) if level_name else _get_primary_level_dir(config_dir)
    affordances_yaml = editable_level_document_path(level_dir, "affordances.yaml")
    if not affordances_yaml.exists():
        raise FileNotFoundError(f"affordances.yaml not found in {level_dir}")
    data = yaml.safe_load(affordances_yaml.read_text())
    mutator(data)
    with open(affordances_yaml, "w") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)
