"""Canonical launch discovery preserves compiler selection, identity and provenance."""

from __future__ import annotations

import importlib
import importlib.util
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.test_townlet.regressions.fixtures.replay_config import with_sequences
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.declarations import DeclarationStore
from townlet.universe.errors import CompilationError

DATA = Path(__file__).resolve().parents[4] / "configs/test/bac_remediation"
SELECTED = "L0_0_minimal"
OTHER = "L0_5_dual_resource"


def _dump(path: Path, documents: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump_all(documents, sort_keys=False), encoding="utf-8")


def _make_pack(root: Path, *, second_level: bool) -> Path:
    """Copy authored YAML DATA only; every generated runtime artifact stays in tmp_path."""
    source = DATA / "feedforward"
    levels = {SELECTED, OTHER} if second_level else {SELECTED}
    for path in sorted(source.rglob("*.yaml")):
        relative = path.relative_to(source)
        if relative.parts[0] == "levels" and relative.parts[1] not in levels:
            continue
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())

    # A complete recurrent replacement ignores the inherited feedforward network.
    brain = yaml.safe_load((DATA / "recurrent/brain.yaml").read_text(encoding="utf-8"))["brain"]
    _dump(root / "levels" / SELECTED / "brain.yaml", [{"brain": brain}])

    learner_path = root / "levels" / SELECTED / "learner.yaml"
    document = yaml.safe_load(learner_path.read_text(encoding="utf-8"))
    learner = document["learner"]
    learner["algorithm"].update(gamma=0.73, target_sync_updates=13, double=True)
    learner["optimizer"]["learning_rate"] = 0.0007
    learner["replay"]["capacity"] = 4321
    with_sequences(learner, length=8, sequence_mode="fixed_full", retention_mode="whole_episode", objective="window_mean")
    _dump(learner_path, [document])
    return root


def _transport(root: Path, mode: str) -> dict[str, Path]:
    locations = {
        "experiment": root / "experiment.yaml",
        "brain": root / "brain.yaml",
        f"levels/{SELECTED}/brain": root / "levels" / SELECTED / "brain.yaml",
        **{f"levels/{SELECTED}/{family}": root / "levels" / SELECTED / f"{family}.yaml" for family in ("learner", "run", "evaluation")},
    }
    paths = sorted(root.rglob("*.yaml"))
    if mode == "renamed":
        for index, path in enumerate(paths):
            relative = path.relative_to(root)
            scope = root / "levels" / relative.parts[1] if relative.parts[0] == "levels" else root
            target = scope / "nested" / f"content-{index}.yaml"
            target.parent.mkdir(parents=True, exist_ok=True)
            path.rename(target)
            locations = {key: target if value == path else value for key, value in locations.items()}
    elif mode == "multidoc":
        scopes = [root, *(root / "levels" / name for name in (SELECTED, OTHER) if (root / "levels" / name).is_dir())]
        for scope in scopes:
            members = [path for path in paths if path.parent == scope]
            documents = [document for path in members for document in yaml.safe_load_all(path.read_text(encoding="utf-8"))]
            target = scope / "nested" / "combined.yaml"
            _dump(target, documents)
            for path in members:
                path.unlink()
            locations = {key: target if value in members else value for key, value in locations.items()}
    else:
        assert mode == "original"
    return locations


def _resolver() -> Any:
    # Keep collection/import/fixture failures distinct from the missing T05 feature.
    name = "townlet.config.resolved_launch"
    assert importlib.util.find_spec(name) is not None, "T05 canonical launch resolver is absent"
    module = importlib.import_module(name)
    assert callable(getattr(module, "resolve_launch", None)), "T05 resolve_launch public API is absent"
    return module.resolve_launch


def _assert_launch(launch: Any, root: Path, reference: Any, locations: dict[str, Path]) -> None:
    assert launch.root == root.resolve()
    assert launch.level_name == SELECTED
    assert launch.compiled.metadata.primary_level == SELECTED
    assert launch.compiled.resume_hash_for_level(SELECTED) == reference.resume_hash_for_level(SELECTED)
    assert launch.compiled.brain_hash == reference.brain_hash
    assert launch.compiled.pack_brain_hash == reference.pack_brain_hash
    assert launch.compiled.brain_hash != launch.compiled.pack_brain_hash
    level = launch.compiled.get_level(SELECTED)
    assert level.brain == reference.brain
    assert level.brain.memory.type == "lstm"

    learner = level.learner
    assert (learner.algorithm.gamma, learner.algorithm.target_sync_updates, learner.algorithm.double) == (0.73, 13, True)
    assert learner.optimizer.learning_rate == 0.0007
    assert learner.replay.capacity == 4321
    assert learner == reference.get_level(SELECTED).learner
    assert level.evaluation == reference.get_level(SELECTED).evaluation
    assert level.run == reference.get_level(SELECTED).run
    assert launch.compiled.exploration_policy_for_level(SELECTED) == reference.exploration_policy_for_level(SELECTED)

    declarations = DeclarationStore.discover(root)
    assert dict(launch.declaration_origins) == {
        declaration.key: declaration.origin.location for declaration in declarations.declarations.values()
    }
    for key, path in locations.items():
        family = key.rsplit("/", 1)[-1]
        scope = SELECTED if key.startswith("levels/") else None
        declaration = declarations.raw_decl(family, scope)
        assert declaration is not None
        assert declaration.origin.path == path.resolve()
        assert declaration.origin.line > 0
        assert launch.declaration_origins[key] == f"{path.resolve()}:{declaration.origin.line}"


def test_pack_level_and_multidoc_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check option and level resolution without writing launch-time cache files."""
    root = _make_pack(tmp_path / "original", second_level=True)
    locations = _transport(root, "original")
    reference = UniverseCompiler().compile(root, primary_level=SELECTED, use_cache=False)
    assert not (root / ".compiled").exists()
    resolve_launch = _resolver()
    launch = resolve_launch(root, level_name=SELECTED)
    _assert_launch(launch, root, reference, locations)
    assert not (root / ".compiled").exists()

    UniverseCompiler().compile(root, primary_level=SELECTED, use_cache=True)
    cache = root / ".compiled" / f"universe-{SELECTED}.msgpack"
    before = cache.read_bytes(), cache.stat().st_mtime_ns
    reads = []
    artifacts = []
    read_cache = UniverseCompiler._read_cache_artifact

    def observe(compiler, path):
        cached = read_cache(compiler, path)
        reads.append((path, cached.resume_hash_for_level(SELECTED) if cached is not None else None))
        artifacts.append(cached)
        return cached

    monkeypatch.setattr(UniverseCompiler, "_read_cache_artifact", observe)
    direct = resolve_launch(root / "levels" / SELECTED, level_name=None)
    _assert_launch(direct, root, reference, locations)
    explicit_direct = resolve_launch(root / "levels" / SELECTED, level_name=SELECTED)
    _assert_launch(explicit_direct, root, reference, locations)
    assert reads == [(cache, reference.resume_hash_for_level(SELECTED))] * 2
    assert direct.compiled is artifacts[0]
    assert explicit_direct.compiled is artifacts[1]
    assert (cache.read_bytes(), cache.stat().st_mtime_ns) == before

    fingerprints = {launch.compiled.metadata.config_hash}
    for mode in ("renamed", "multidoc"):
        transported_root = _make_pack(tmp_path / mode, second_level=True)
        transported_locations = _transport(transported_root, mode)
        uncached = UniverseCompiler().compile(transported_root, primary_level=SELECTED, use_cache=False)
        assert uncached.resume_hash_for_level(SELECTED) == reference.resume_hash_for_level(SELECTED)
        resolved = resolve_launch(transported_root, level_name=SELECTED)
        _assert_launch(resolved, transported_root, uncached, transported_locations)
        _assert_launch(
            resolve_launch(transported_root / "levels" / SELECTED, level_name=None), transported_root, uncached, transported_locations
        )
        fingerprints.add(resolved.compiled.metadata.config_hash)
    assert len(fingerprints) > 1


def test_single_level_pack_needs_no_implicit_primary_fallback(tmp_path: Path) -> None:
    root = _make_pack(tmp_path / "single", second_level=False)
    locations = _transport(root, "multidoc")
    reference = UniverseCompiler().compile(root, primary_level=SELECTED, use_cache=False)
    _assert_launch(_resolver()(root, level_name=None), root, reference, locations)


@pytest.mark.parametrize("level_name", [None, "not_a_declared_level"])
def test_ambiguous_or_unknown_level_is_located(tmp_path: Path, level_name: str | None) -> None:
    root = _make_pack(tmp_path / "ambiguous", second_level=True)
    _transport(root, "renamed")
    UniverseCompiler().compile(root, primary_level=SELECTED, use_cache=False)
    resolve_launch = _resolver()
    with pytest.raises(CompilationError) as error:
        resolve_launch(root, level_name=level_name)
    assert str(root.resolve()) in str(error.value)
    assert re.search(r":\d+\b", str(error.value))


@pytest.mark.parametrize("defect", ["missing_experiment", "missing_run", "duplicate_brain", "conflicting_run"])
def test_invalid_declarations_refuse_with_source_location(tmp_path: Path, defect: str) -> None:
    root = _make_pack(tmp_path / defect, second_level=True)
    _transport(root, "renamed")
    UniverseCompiler().compile(root, primary_level=SELECTED, use_cache=False)
    resolve_launch = _resolver()
    declarations = DeclarationStore.discover(root)
    family = "experiment" if defect == "missing_experiment" else "brain" if defect == "duplicate_brain" else "run"
    scope = None if family in {"experiment", "brain"} else SELECTED
    declaration = declarations.raw_decl(family, scope)
    assert declaration is not None
    duplicate: Path | None = None
    if defect.startswith("missing_"):
        declaration.origin.path.unlink()
    else:
        duplicate = declaration.origin.path.parent / "collision.yaml"
        document = yaml.safe_load(declaration.origin.path.read_text(encoding="utf-8"))
        if defect == "conflicting_run":
            document["run"]["identity"]["seed"] = 43
        _dump(duplicate, [document])

    with pytest.raises(CompilationError) as error:
        resolve_launch(root, level_name=SELECTED)
    assert family in str(error.value).lower()
    assert str(root.resolve()) in str(error.value)
    assert re.search(r":\d+\b", str(error.value))
    if duplicate is not None:
        assert str(duplicate.resolve()) in str(error.value)
