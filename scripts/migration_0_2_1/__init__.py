"""Copy a 0.2.0, 0.2.1 or 0.3.0 pack, or a directory of packs, and convert the copy for the current loader."""

import shutil
import stat
from collections.abc import Callable
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from townlet.universe.declarations import YAML_SUFFIXES, DeclarationLoader, config_documents, is_hidden

from . import current, evaluation, explicit_fields, expressions, groups, learner, levels, profiles, q_head, recording, regions


def _check_documents(root: Path) -> None:
    """Use the compiler's duplicate-key check even for declarations that will move."""
    paths = config_documents(root)
    if not paths:
        raise ValueError(f"No YAML declarations under {root}")
    for path in paths:
        try:
            with path.open(encoding="utf-8") as stream:
                list(yaml.load_all(stream, Loader=DeclarationLoader))
        except (ValueError, yaml.YAMLError) as exc:
            raise ValueError(f"{path}: {exc}") from exc


def _require_new_path(destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {destination}")


def _has_level(root: Path) -> bool:
    return any(
        child.is_dir() and not is_hidden(root, child)
        for directory in root.rglob("levels")
        if directory.is_dir() and not directory.is_symlink()
        for child in directory.iterdir()
    )


def _publish(source: Path, destination: Path, apply: Callable[[Path], None]) -> None:
    """Publish a new directory only after every step has succeeded on a private copy."""
    source = source.resolve(strict=True)
    if not source.is_dir() or not _has_level(source):
        raise ValueError(f"Expected a pack root or directory of packs with a visible levels/<id>/ under {source}")
    _require_new_path(destination)
    if destination.resolve().is_relative_to(source):
        raise ValueError(f"Destination cannot be inside the source tree at {source}")

    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "packs"
        shutil.copytree(source, stage, symlinks=True, ignore=shutil.ignore_patterns(".compiled", ".git"))
        for path in chain((stage,), stage.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Materialize the symlink before migration at {path.relative_to(stage)}")
            # copytree preserves permissions. A read-only source is valid input.
            if path.is_dir() or path.suffix in YAML_SUFFIXES:
                mode = stat.S_IMODE(path.stat().st_mode)
                if not mode & stat.S_IWUSR:
                    path.chmod(mode | stat.S_IWUSR)
        try:
            _check_documents(stage)
            apply(stage)
            _check_documents(stage)
        except (FileExistsError, ValueError, yaml.YAMLError) as exc:
            # Point the author at their inputs. The staging tree is about to disappear.
            error = FileExistsError if isinstance(exc, FileExistsError) else ValueError
            raise error(str(exc).replace(str(stage), str(source))) from exc
        _require_new_path(destination)
        stage.rename(destination)


def migrate_4_to_5(source: Path, destination: Path) -> None:
    """Move an explicit schema-4 pack or tree to schema 5, leaving earlier migrations out."""
    _publish(source, destination, groups.migrate)


def _upgrade(stage: Path) -> None:
    levels.migrate(stage)
    q_head.migrate(stage)
    regions.migrate(stage)
    profiles.migrate(stage)
    recording.migrate(stage)
    explicit_fields.migrate(stage)
    evaluation.migrate(stage)
    learner.migrate(stage)
    groups.migrate(stage, allow_fragments=True)
    expressions.migrate(stage)
    learner.migrate_l2_template(stage)
    current.migrate(stage)


def migrate(source: Path, destination: Path) -> None:
    """Convert a 0.2.0, schema-4, 0.2.1 or 0.3.0 pack or tree for the current loader."""
    _publish(source, destination, _upgrade)
