"""Tests for compiler cache helper utilities."""

from __future__ import annotations

import os
import shutil
from importlib import import_module
from pathlib import Path

import msgpack  # type: ignore[import]
import pytest
import yaml

import townlet.universe.compiler as compiler_module
from townlet.config.resolved_launch import resolve_launch
from townlet.demo.presentation import build_bar_roster
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.declarations import DeclarationStore
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError
from townlet.universe.parsed_pack import ParsedPack


def _copy_experiment(tmp_path: Path, source: Path | None = None) -> Path:
    """Copy an experiment directory into tmp_path."""
    experiment_src = source or Path("configs/test/model_config")
    dest = tmp_path / experiment_src.name
    shutil.copytree(experiment_src, dest, ignore=shutil.ignore_patterns(".compiled"))
    return dest


def test_typed_family_views_survive_pack_defaults_replacements_and_cache(tmp_path: Path) -> None:
    pack = _copy_experiment(tmp_path)
    first = pack / "levels/L0_test"
    second = shutil.copytree(first, pack / "levels/L1")
    arena = (first / "arena.yaml").rename(pack / "arena.yaml")
    for path, high in [(arena, 1), (second / "arena.yaml", 2)]:
        document = yaml.safe_load(path.read_text())
        document["arena"]["zones"] = {"corner": {"box": [[0, 0], [high, high]]}}
        path.write_text(yaml.safe_dump(document))
    override = yaml.safe_load((pack / "brain.yaml").read_text())
    override["brain"]["encoder"]["hidden"] = [64]
    (second / "brain.yaml").write_text(yaml.safe_dump(override))

    compiler = UniverseCompiler()
    fresh = compiler.compile(pack, use_cache=True)
    cached = CompiledUniverse.load_from_cache(compiler.cache_artifact_path(pack, fresh.metadata.provenance_id))
    authored = ParsedPack.from_experiment_dir(pack)
    for compiled in (fresh, cached):
        assert compiled.declared_variables == authored.variables
        assert compiled.declared_effects == authored.effects
        for name, edge in (("L0_test", 2), ("L1", 3)):
            level = compiled.get_level(name)
            assert level.authored_settings.progress_measure == level.settings.progress_measure == "episode_length"
            assert level.measures == authored.levels[name].measures
            assert level.brain == authored.brain_for_level(authored.levels[name])
            assert ("brain" in level.replacements) == (name == "L1")
            assert set(level.arena.arena.zones["corner"].cells) == {(i, j) for i in range(edge) for j in range(edge)}
            assert authored.levels[name].arena.arena.zones["corner"].box == ((0, 0), (edge - 1, edge - 1))
            assert level.family_hashes == fresh.get_level(name).family_hashes


def test_typed_family_access_rejects_an_unrelated_declaration(tmp_path: Path) -> None:
    compiled = UniverseCompiler().compile(_copy_experiment(tmp_path), use_cache=False)
    # Inject an internal fault. Edits to a public family view are isolated.
    compiled._family_values["variables"] = compiled.actions
    with pytest.raises(ValueError, match="variables.*VariablesConfig"):
        _ = compiled.declared_variables
    compiled._family_values["effects"] = compiled.actions
    with pytest.raises(ValueError, match="effects.*EffectsConfig"):
        _ = compiled.declared_effects


def test_cache_directory_resolves_inside_config_dir(tmp_path: Path) -> None:
    compiler = UniverseCompiler()
    config_dir = tmp_path / "pack"
    config_dir.mkdir()

    cache_dir = compiler._cache_directory_for(config_dir)

    assert cache_dir == config_dir / ".compiled"


def test_prepare_cache_directory_creates_directory(tmp_path: Path) -> None:
    compiler = UniverseCompiler()
    cache_dir = tmp_path / ".compiled"

    compiler._prepare_cache_directory(cache_dir)

    assert cache_dir.exists()
    assert cache_dir.is_dir()


def test_prepare_cache_directory_errors_when_path_is_file(tmp_path: Path) -> None:
    compiler = UniverseCompiler()
    cache_dir = tmp_path / ".compiled"
    cache_dir.write_text("not a directory")

    with pytest.raises(RuntimeError):
        compiler._prepare_cache_directory(cache_dir)


def test_compile_writes_the_artifact_at_its_provenance_path(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    compiler = UniverseCompiler()

    compiled = compiler.compile(config_dir, use_cache=True)

    artifact_path = compiler.cache_artifact_path(config_dir, compiled.metadata.provenance_id)
    assert list((config_dir / ".compiled").glob("universe-*.msgpack")) == [artifact_path]


def test_compile_uses_cache_when_hash_matches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_dir = _copy_experiment(tmp_path)
    arena = config_dir / "levels" / "L0_test" / "arena.yaml"
    source = yaml.safe_load(arena.read_text())
    # The artifact carries the resulting free cells, not the authored box.
    source["arena"]["zones"] = {"corner": {"box": [[0, 0], [2, 2]]}}
    arena.write_text(yaml.safe_dump(source))

    builder = UniverseCompiler()
    builder.compile(config_dir, use_cache=True)

    flag = {"lowering_called": False}

    def _fail_lowering(_cls: type[ParsedPack], _store: DeclarationStore):
        flag["lowering_called"] = True
        raise AssertionError("DTO lowering should not run when loading from cache")

    monkeypatch.setattr(ParsedPack, "from_declarations", classmethod(_fail_lowering))

    cached_compiler = UniverseCompiler()
    compiled = cached_compiler.compile(config_dir, use_cache=True)

    assert not flag["lowering_called"]
    assert compiled.metadata.universe_name == "Model Config (Test)"


@pytest.mark.parametrize("edit", ["pack", "envelope", "priority", "replacement"])
def test_cache_rebuilds_if_embedded_declarations_disagree_with_the_pack(tmp_path: Path, edit: str) -> None:
    config_dir = _copy_experiment(tmp_path)
    compiler = UniverseCompiler()
    if edit == "priority":
        rules = config_dir / "levels" / "L0_test" / "rules.yaml"
        source = yaml.safe_load(rules.read_text())
        source["rules"]["rules"][0]["priority"] = 0
        rules.write_text(yaml.safe_dump(source, sort_keys=False))
    original = compiler.compile(config_dir)
    path = compiler.cache_artifact_path(config_dir, original.metadata.provenance_id)
    payload = original.to_dict()
    level = payload["all_levels"]["L0_test"]
    if edit == "pack":
        # A disabled item catalog and an absent one have the same runtime identity.
        assert payload["items_catalog"] is not None
        payload["items_catalog"] = None
    elif edit == "envelope":
        level["run"]["envelope"]["output_subdir"] = "another-output"
    elif edit == "priority":
        # Null resolves to the same zero-based priority as the explicit zero.
        level["rules"]["rules"][0]["priority"] = None
    else:
        assert level["brain_replaced"] is False
        level["brain_replaced"] = True
    path.write_bytes(msgpack.packb(payload, use_bin_type=True))

    # Internally consistent products and matching provenance alone cannot prove freshness.
    altered = CompiledUniverse.load_from_cache(path)
    assert altered.metadata == original.metadata
    assert compiler.cache_staleness(altered, config_dir)
    rebuilt = compiler.compile(config_dir)
    for restored in (rebuilt, CompiledUniverse.load_from_cache(path)):
        assert restored.family_values == original.family_values
        assert restored.get_level("L0_test").family_values == original.get_level("L0_test").family_values
        assert restored.get_level("L0_test").replacements == original.get_level("L0_test").replacements


@pytest.mark.parametrize("reorder", ["artifact", "source"])
def test_cache_preserves_authored_meter_order_even_when_mtime_is_unchanged(tmp_path: Path, reorder: str) -> None:
    config_dir = _copy_experiment(tmp_path, Path("configs/default_curriculum"))
    compiler = UniverseCompiler()
    original = compiler.compile(config_dir)
    path = compiler.cache_artifact_path(config_dir, original.metadata.provenance_id)
    if reorder == "artifact":
        payload = original.to_dict()
        meters = payload["presentation"]["meters"]
        payload["presentation"]["meters"] = dict(reversed(meters.items()))
        path.write_bytes(msgpack.packb(payload, use_bin_type=True))
    else:
        source = config_dir / "presentation.yaml"
        stat = source.stat()
        document = yaml.safe_load(source.read_text())
        meters = document["presentation"]["meters"]
        document["presentation"]["meters"] = dict(reversed(meters.items()))
        source.write_text(yaml.safe_dump(document, sort_keys=False))
        os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    stale = CompiledUniverse.load_from_cache(path)
    expected = build_bar_roster(compiler.compile(config_dir, use_cache=False), "L0_0_minimal")
    assert build_bar_roster(stale, "L0_0_minimal") != expected
    assert compiler.cache_staleness(stale, config_dir)
    rebuilt = compiler.compile(config_dir)
    if reorder == "source":
        assert rebuilt.metadata.config_hash != original.metadata.config_hash
    assert build_bar_roster(rebuilt, "L0_0_minimal") == expected
    assert compiler.cache_staleness(rebuilt, config_dir) == []


def test_compile_rebuilds_cache_when_hash_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_dir = _copy_experiment(tmp_path)
    builder = UniverseCompiler()
    builder.compile(config_dir, use_cache=True)

    original_lowering = ParsedPack.from_declarations
    counter = {"calls": 0}

    def _wrapped_lowering(_cls: type[ParsedPack], store: DeclarationStore):
        counter["calls"] += 1
        return original_lowering(store)

    monkeypatch.setattr(ParsedPack, "from_declarations", classmethod(_wrapped_lowering))

    UniverseCompiler().compile(config_dir, use_cache=True)
    assert counter["calls"] == 0, "control: an unedited pack is served from the cache"

    training_path = config_dir / "levels" / "L0_test" / "run.yaml"
    training_text = training_path.read_text()
    edited = training_text.replace("episodes: 10000", "episodes: 10001")
    assert edited != training_text, "fixture drifted: the edit must change the pack"
    training_path.write_text(edited)

    refreshed = UniverseCompiler().compile(config_dir, use_cache=True)

    assert counter["calls"] == 1
    assert refreshed.get_level("L0_test").run.identity.episodes == 10001


@pytest.mark.parametrize("copy_fingerprint", [False, True], ids=["old-address-only", "current-fingerprint"])
def test_an_old_artifact_at_the_current_address_is_not_served(tmp_path: Path, copy_fingerprint: bool) -> None:
    """The address is derived from provenance, but the bytes found there are still checked against it."""
    config_dir = _copy_experiment(tmp_path)
    compiler = UniverseCompiler()
    old = compiler.compile(config_dir, use_cache=True)
    old_path = compiler.cache_artifact_path(config_dir, old.metadata.provenance_id)
    run = config_dir / "levels" / "L0_test" / "run.yaml"
    assert "episodes: 10000" in run.read_text()
    run.write_text(run.read_text().replace("episodes: 10000", "episodes: 10001"))
    fresh = compiler.compile(config_dir, use_cache=False)
    new_path = compiler.cache_artifact_path(config_dir, fresh.metadata.provenance_id)
    assert new_path != old_path
    if copy_fingerprint:
        # The artifact's run hash and derived products still agree with the old episode count.
        payload = old.to_dict()
        for key in ("config_hash", "config_mtime", "provenance_id"):
            payload["metadata"][key] = getattr(fresh.metadata, key)
        new_path.write_bytes(msgpack.packb(payload, use_bin_type=True))
        misplaced = CompiledUniverse.load_from_cache(new_path)
        assert misplaced.get_level("L0_test").run.identity.episodes == 10000
        assert compiler.cache_staleness(misplaced, config_dir)
    else:
        shutil.copyfile(old_path, new_path)  # the mislabel: the old bytes under the new name

    served = UniverseCompiler().compile(config_dir, use_cache=True)

    assert served.metadata.provenance_id == fresh.metadata.provenance_id, "served the mislabelled artifact"
    assert served.get_level("L0_test").run.identity.episodes == 10001


@pytest.mark.parametrize(
    ("source", "site"),
    [
        ("effects.yaml", "effects:effect_definitions[0].on_tick[0].value"),
        ("levels/L0_effects/rules.yaml", "levels/L0_effects/rules:rules[0].condition"),
        ("actions.yaml", "actions:WAIT:when"),
    ],
)
def test_cache_rebuilds_when_only_the_expression_origin_is_stale(tmp_path: Path, source: str, site: str) -> None:
    pack = _copy_experiment(tmp_path, Path("configs/test/effects_smoke"))
    compiler = UniverseCompiler()
    original = compiler.compile(pack)
    path = pack / source
    if source == "effects.yaml":
        path.rename(pack / "moved-effects.yml")
    elif source == "actions.yaml":
        path.write_text("  " + path.read_text().replace("\n", "\n  "))
    else:
        path.write_text("# Shift the rule down one line\n" + path.read_text())
    current = compiler.compile(pack, use_cache=False)

    # Relabel the old artifact with the current metadata. Its declarations and proofs still agree.
    payload = original.to_dict()
    payload["metadata"] = current.to_dict()["metadata"]
    artifact = compiler.cache_artifact_path(pack, current.metadata.provenance_id)
    artifact.write_bytes(msgpack.packb(payload, use_bin_type=True))
    stale = CompiledUniverse.load_from_cache(artifact)
    expected = DeclarationStore.discover(pack).source_map.lookup_origin(site)
    assert expected is not None
    assert any(site in reason for reason in compiler.cache_staleness(stale, pack))

    for restored in (compiler.compile(pack), CompiledUniverse.load_from_cache(artifact)):
        expressions = restored.effect_expressions if source == "effects.yaml" else restored.get_level("L0_effects").level_expressions
        assert expressions[site].origin == expected
        assert compiler.cache_staleness(restored, pack) == []


def test_cache_rejects_a_float_line_number_equal_to_the_authored_integer(tmp_path: Path) -> None:
    pack = _copy_experiment(tmp_path)
    compiler = UniverseCompiler()
    original = compiler.compile(pack)
    artifact = compiler.cache_artifact_path(pack, original.metadata.provenance_id)
    site = "levels/L0_test/rules:rules[0].condition"
    payload = original.to_dict()
    origin = payload["all_levels"]["L0_test"]["level_expressions"][site][-1]
    origin[1] = float(origin[1])
    artifact.write_bytes(msgpack.packb(payload, use_bin_type=True))

    served = compiler.compile(pack).get_level("L0_test").level_expressions[site]
    assert served.origin.location == original.get_level("L0_test").level_expressions[site].origin.location


def test_cache_relocates_non_expression_source_marks_after_edit(tmp_path: Path) -> None:
    pack = _copy_experiment(tmp_path)
    compiler = UniverseCompiler()
    initial = compiler.compile(pack)
    key = "levels/L0_test/run:identity.seed"
    path = initial.source_map.origins[key].path
    path.write_text("# Revised seed guidance\n" + path.read_text())
    current = compiler.compile(pack, use_cache=False)
    payload = initial.to_dict()
    payload["metadata"] = current.to_dict()["metadata"]
    artifact = compiler.cache_artifact_path(pack, current.metadata.provenance_id)
    artifact.write_bytes(msgpack.packb(payload, use_bin_type=True))
    assert compiler.cache_staleness(CompiledUniverse.load_from_cache(artifact), pack)
    assert current.source_map.origins[key] != initial.source_map.origins[key]
    for restored in (compiler.compile(pack), CompiledUniverse.load_from_cache(artifact)):
        assert restored.source_map.origins[key] == current.source_map.origins[key]
        assert compiler.cache_staleness(restored, pack) == []


def test_malformed_cache_timestamp_cannot_prevent_recompile(tmp_path: Path) -> None:
    pack = _copy_experiment(tmp_path)
    compiler = UniverseCompiler()
    fresh = compiler.compile(pack)
    path = compiler.cache_artifact_path(pack, fresh.metadata.provenance_id)
    payload = fresh.to_dict()
    payload["metadata"]["config_mtime"] = "yesterday"
    path.write_bytes(msgpack.packb(payload, use_bin_type=True))
    rebuilt = compiler.compile(pack)
    assert rebuilt.metadata.config_mtime == fresh.metadata.config_mtime
    assert compiler.cache_staleness(CompiledUniverse.load_from_cache(path), pack) == []


@pytest.mark.parametrize("field", ["compiler_version", "python_version", "torch_version", "pydantic_version"])
def test_cache_rebuilds_when_a_recorded_version_contradicts_the_current_provenance(tmp_path: Path, field: str) -> None:
    pack = _copy_experiment(tmp_path)
    compiler = UniverseCompiler()
    fresh = compiler.compile(pack)
    artifact = compiler.cache_artifact_path(pack, fresh.metadata.provenance_id)
    payload = fresh.to_dict()
    payload["metadata"][field] = "obsolete"
    artifact.write_bytes(msgpack.packb(payload, use_bin_type=True))
    stored = CompiledUniverse.load_from_cache(artifact)
    assert any(field in reason for reason in compiler.cache_staleness(stored, pack))
    for restored in (compiler.compile(pack), CompiledUniverse.load_from_cache(artifact)):
        assert getattr(restored.metadata, field) == getattr(fresh.metadata, field)
        assert compiler.cache_staleness(restored, pack) == []


def test_cache_freshness_ignores_a_commit_that_left_the_sources_unchanged(tmp_path: Path) -> None:
    pack = _copy_experiment(tmp_path)
    compiler = UniverseCompiler()
    payload = compiler.compile(pack).to_dict()
    payload["metadata"]["compiler_git_sha"] = "f" * 40
    assert compiler.cache_staleness(CompiledUniverse.from_dict(payload), pack) == []


def test_config_hash_includes_relative_yaml_paths(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    original_hash = DeclarationStore.discover(config_dir).config_hash()

    (config_dir / "levels" / "L0_test").rename(config_dir / "levels" / "L1_test")

    assert DeclarationStore.discover(config_dir).config_hash() != original_hash


def test_config_hash_reuses_discovery_snapshot_across_roots_and_line_endings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = Path("configs/test/model_config")
    expected = DeclarationStore.discover(source).config_hash()
    config_dir = _copy_experiment(tmp_path, source)
    run = config_dir / "levels" / "L0_test" / "run.yaml"
    run.write_text(run.read_text(), newline="\r\n")
    snapshot = DeclarationStore.discover(config_dir)
    run.write_text("run: [")

    def forbid_reparse(*args, **kwargs):
        pytest.fail("Fingerprinting must reuse the captured source without another YAML parse")

    monkeypatch.setattr(yaml, "load_all", forbid_reparse)
    assert snapshot.config_hash() == expected


def test_config_hash_separates_paths_from_source_text(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    run = config_dir / "levels" / "L0_test" / "run.yaml"
    body = "\n" + run.read_text()
    # Both spellings yield the same bytes if a hash simply concatenates path and text.
    run.write_text("#notes.yaml" + body)
    before = DeclarationStore.discover(config_dir).config_hash()
    run.rename(run.with_name("run.yaml#notes.yaml")).write_text(body)
    assert DeclarationStore.discover(config_dir).config_hash() != before


def test_origin_shift_invalidates_cache_at_unchanged_mtime_without_changing_identity(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    compiler = UniverseCompiler()
    original = compiler.compile(config_dir)
    run = config_dir / "levels" / "L0_test" / "run.yaml"
    stat = run.stat()
    run.write_text("# Launch settings\n" + run.read_text())
    os.utime(run, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    assert DeclarationStore.discover(config_dir).source_map.exact("levels/L0_test/run") == f"{run}:2"
    assert compiler.cache_staleness(original, config_dir)
    rebuilt = compiler.compile(config_dir)
    assert rebuilt.metadata.config_hash != original.metadata.config_hash
    assert rebuilt.metadata.config_mtime == original.metadata.config_mtime
    assert rebuilt.get_level("L0_test").family_hashes == original.get_level("L0_test").family_hashes


@pytest.mark.parametrize("invalid", ["run: [", "run: {}\nrun: {}\n"], ids=["syntax", "duplicate"])
def test_invalid_yaml_is_refused_before_cache_lookup(tmp_path: Path, invalid: str) -> None:
    config_dir = _copy_experiment(tmp_path)
    compiler = UniverseCompiler()
    compiler.compile(config_dir)
    run = config_dir / "levels" / "L0_test" / "run.yaml"
    run.write_text(invalid)

    with pytest.raises(CompilationError) as refused:
        compiler.compile(config_dir)
    assert any(
        issue.code == ErrorCode.YAML_SYNTAX_ERROR and issue.location and issue.location.startswith(f"{run}:")
        for issue in refused.value.issues
    )


def test_cache_write_refuses_source_changed_after_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_dir = _copy_experiment(tmp_path)
    run = config_dir / "levels" / "L0_test" / "run.yaml"
    lower = ParsedPack.from_declarations

    def edit_during_compile(cls: type[ParsedPack], store: DeclarationStore) -> ParsedPack:
        raw = lower(store)
        stat = run.stat()
        run.write_text("# Changed while compiling\n" + run.read_text())
        os.utime(run, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        return raw

    monkeypatch.setattr(ParsedPack, "from_declarations", classmethod(edit_during_compile))
    with pytest.raises(CompilationError) as refused:
        UniverseCompiler().compile(config_dir)
    assert [issue.code for issue in refused.value.issues] == [ErrorCode.CONFIG_CHANGED]
    assert not list((config_dir / ".compiled").glob("*.msgpack"))


@pytest.mark.parametrize("cached", [False, True])
def test_launch_never_pairs_old_origins_with_new_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cached: bool) -> None:
    pack = _copy_experiment(tmp_path)
    reference = UniverseCompiler().compile(pack, use_cache=cached)
    level = "L0_test"
    key = f"levels/{level}/run"
    old = (pack / key).with_suffix(".yaml")
    moved = old.with_name("relocated.yml")
    discover = DeclarationStore.discover

    def edit_after_selection(cls, root):
        snapshot = discover(root)
        if not moved.exists():
            source = yaml.safe_load(old.read_text())
            source["run"]["identity"]["seed"] = 41
            old.rename(moved)
            moved.write_text("# changed during launch\n" + yaml.safe_dump(source, sort_keys=False))
        return snapshot

    monkeypatch.setattr(DeclarationStore, "discover", classmethod(edit_after_selection))
    try:
        launch = resolve_launch(pack, level_name=None)
    except CompilationError as exc:
        assert [issue.code for issue in exc.issues] == [ErrorCode.CONFIG_CHANGED]
    else:
        assert launch.declaration_origins[key] == launch.compiled.source_map.lookup(key) == f"{old}:1"
        assert launch.compiled.resume_hash_for_level(level) == reference.resume_hash_for_level(level)
        assert launch.compiled.get_level(level).run.identity.seed == reference.get_level(level).run.identity.seed
    assert moved.exists()
    updated = resolve_launch(pack, level_name=None)
    assert updated.declaration_origins[key] == updated.compiled.source_map.lookup(key) == f"{moved}:2"
    assert updated.compiled.get_level(level).run.identity.seed == 41
    assert updated.compiled.resume_hash_for_level(level) != reference.resume_hash_for_level(level)
    assert len(list((pack / ".compiled").glob("*.msgpack"))) == int(cached)


@pytest.mark.parametrize("dependency", ["sys", "torch", "pydantic", "pydantic_core", "yaml", "msgpack", "numpy", "pyparsing"])
def test_dependency_upgrade_invalidates_warm_cache_without_changing_pack_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dependency: str
) -> None:
    config_dir = _copy_experiment(tmp_path)
    compiler = UniverseCompiler()
    original = compiler.compile(config_dir)
    old_path = compiler.cache_artifact_path(config_dir, original.metadata.provenance_id)
    assert compiler.cache_staleness(original, config_dir) == []
    monkeypatch.setattr(import_module(dependency), "version" if dependency == "sys" else "__version__", "99.0.0")

    assert any("provenance" in reason for reason in compiler.cache_staleness(original, config_dir))
    rebuilt = compiler.compile(config_dir)
    new_path = compiler.cache_artifact_path(config_dir, rebuilt.metadata.provenance_id)
    assert new_path != old_path and new_path.is_file() and not old_path.exists()
    assert rebuilt.metadata.config_hash == original.metadata.config_hash
    assert rebuilt.family_hashes == original.family_hashes
    assert rebuilt.get_level("L0_test").family_hashes == original.get_level("L0_test").family_hashes
    assert compiler.cache_staleness(rebuilt, config_dir) == []


def test_compile_rebuilds_cache_when_compiler_provenance_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_dir = _copy_experiment(tmp_path)
    builder = UniverseCompiler()
    builder.compile(config_dir, use_cache=True)

    original_lowering = ParsedPack.from_declarations
    counter = {"calls": 0}

    def _wrapped_lowering(_cls: type[ParsedPack], store: DeclarationStore):
        counter["calls"] += 1
        return original_lowering(store)

    monkeypatch.setattr(compiler_module, "COMPILER_VERSION", "99.0-test")
    monkeypatch.setattr(ParsedPack, "from_declarations", classmethod(_wrapped_lowering))

    UniverseCompiler().compile(config_dir, use_cache=True)

    assert counter["calls"] == 1


def test_compile_recovers_from_corrupted_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_dir = _copy_experiment(tmp_path)
    compiler = UniverseCompiler()
    compiled = compiler.compile(config_dir, use_cache=True)

    cache_path = compiler.cache_artifact_path(config_dir, compiled.metadata.provenance_id)
    cache_path.write_bytes(b"corrupted")

    original_lowering = ParsedPack.from_declarations
    counter = {"calls": 0}

    def _wrapped_lowering(_cls: type[ParsedPack], store: DeclarationStore):
        counter["calls"] += 1
        return original_lowering(store)

    monkeypatch.setattr(ParsedPack, "from_declarations", classmethod(_wrapped_lowering))

    UniverseCompiler().compile(config_dir, use_cache=True)

    assert counter["calls"] == 1


@pytest.mark.parametrize(
    "missing_field",
    [
        "compiled_vfs_profiles",
        "compiled_effect_catalog",
        "vfs_evaluation_marks",
        "source_map",
        "all_levels",
    ],
)
def test_direct_cache_load_rejects_missing_current_schema_optional_value_fields(tmp_path: Path, missing_field: str) -> None:
    config_dir = _copy_experiment(tmp_path)
    compiler = UniverseCompiler()
    compiled = compiler.compile(config_dir, use_cache=True)

    payload = compiled.to_dict()
    payload.pop(missing_field)
    stale_path = tmp_path / f"missing-current-schema-{missing_field}.msgpack"
    stale_path.write_bytes(msgpack.packb(payload, use_bin_type=True))

    with pytest.raises(ValueError, match=f"missing required field '{missing_field}'"):
        CompiledUniverse.load_from_cache(stale_path)


@pytest.mark.parametrize(
    ("section", "missing_field"),
    [
        ("action_metadata", "actions"),
        ("action_metadata", "labels"),
        ("action_metadata", "label_description"),
        ("action_metadata", "label_domain"),
        ("runtime_action_space", "actions"),
        ("runtime_action_space", "substrate_action_count"),
        ("runtime_action_space", "custom_action_count"),
        ("runtime_action_space", "affordance_action_count"),
        ("runtime_action_space", "enabled_action_names"),
        ("affordance_metadata", "affordances"),
    ],
)
def test_direct_cache_load_rejects_missing_metadata_collection_fields(tmp_path: Path, section: str, missing_field: str) -> None:
    config_dir = _copy_experiment(tmp_path)
    compiler = UniverseCompiler()
    compiled = compiler.compile(config_dir, use_cache=True)

    payload = compiled.to_dict()
    payload["all_levels"]["L0_test"][section].pop(missing_field)
    stale_path = tmp_path / f"missing-{section}-{missing_field}.msgpack"
    stale_path.write_bytes(msgpack.packb(payload, use_bin_type=True))

    with pytest.raises(ValueError, match=f"missing required field 'all_levels.L0_test.{section}.{missing_field}'"):
        CompiledUniverse.load_from_cache(stale_path)


@pytest.mark.parametrize(
    "missing_field",
    ["drive_hash", "level_hash", "affordances_hash", "learner_hash", "run_hash", "evaluation_hash"],
)
def test_direct_cache_load_rejects_missing_level_provenance_fields(tmp_path: Path, missing_field: str) -> None:
    config_dir = _copy_experiment(tmp_path)
    compiler = UniverseCompiler()
    compiled = compiler.compile(config_dir, use_cache=True)

    payload = compiled.to_dict()
    payload["all_levels"]["L0_test"].pop(missing_field)
    stale_path = tmp_path / f"missing-level-provenance-{missing_field}.msgpack"
    stale_path.write_bytes(msgpack.packb(payload, use_bin_type=True))

    with pytest.raises(ValueError, match=f"missing required field 'all_levels.L0_test.{missing_field}'"):
        CompiledUniverse.load_from_cache(stale_path)


@pytest.mark.parametrize(
    "missing_field",
    [
        "token_spec",
        "token_type_schema_hash",
        "layout_hash",
        "vfs_variables",
        "variable_schema_hash",
        "observation_schema_hash",
        "action_schema_hash",
        "transition_graph_hash",
        "vfs_hash",
    ],
)
def test_direct_cache_load_rejects_missing_required_level_fields(tmp_path: Path, missing_field: str) -> None:
    config_dir = _copy_experiment(tmp_path)
    compiler = UniverseCompiler()
    compiled = compiler.compile(config_dir, use_cache=True)

    payload = compiled.to_dict()
    payload["all_levels"]["L0_test"].pop(missing_field, None)
    stale_path = tmp_path / f"missing-level-{missing_field}.msgpack"
    stale_path.write_bytes(msgpack.packb(payload, use_bin_type=True))

    with pytest.raises(ValueError, match=f"missing required field 'all_levels.L0_test.{missing_field}'"):
        CompiledUniverse.load_from_cache(stale_path)


@pytest.mark.parametrize(
    "missing_field",
    [
        "token_spec",
        "token_type_schema_hash",
        "layout_hash",
        "vfs_variables",
        "variable_schema_hash",
        "observation_schema_hash",
        "action_schema_hash",
        "transition_graph_hash",
        "vfs_hash",
    ],
)
def test_compile_cache_fast_path_recovers_from_missing_required_fields(tmp_path: Path, missing_field: str) -> None:
    config_dir = _copy_experiment(tmp_path)
    compiler = UniverseCompiler()
    compiled = compiler.compile(config_dir, use_cache=True)

    payload = compiled.to_dict()
    payload["all_levels"]["L0_test"].pop(missing_field)
    compiler.cache_artifact_path(config_dir, compiled.metadata.provenance_id).write_bytes(msgpack.packb(payload, use_bin_type=True))

    recompiled = UniverseCompiler().compile(config_dir, use_cache=True)

    assert recompiled.metadata.universe_name == "Model Config (Test)"
    assert recompiled.get_level("L0_test").token_spec.total_dims > 0


def test_compile_rejects_null_enabled_affordances_in_level(tmp_path: Path) -> None:
    """Null is not an alias for all affordances; the required field is an exact list."""
    config_dir = _copy_experiment(tmp_path)

    training_path = config_dir / "levels" / "L0_test" / "level.yaml"
    training = yaml.safe_load(training_path.read_text())
    training["level"]["enabled_affordances"] = None
    training_path.write_text(yaml.safe_dump(training))

    with pytest.raises((CompilationError, ValueError), match="enabled_affordances"):
        UniverseCompiler().compile(config_dir, use_cache=True)


def test_cache_preserves_explicit_empty_enabled_affordances(tmp_path: Path) -> None:
    """An explicit empty list means deploy no affordances on compile and cache load."""
    config_dir = _copy_experiment(tmp_path)

    training_path = config_dir / "levels" / "L0_test" / "level.yaml"
    training = yaml.safe_load(training_path.read_text())
    training["level"]["enabled_affordances"] = []
    training_path.write_text(yaml.safe_dump(training))
    arena_path = config_dir / "levels" / "L0_test" / "arena.yaml"
    arena = yaml.safe_load(arena_path.read_text())
    arena["arena"]["placement"]["affordances"] = {}
    arena_path.write_text(yaml.safe_dump(arena))
    # Shaping on an affordance the level does not deploy is refused, so the drive stops naming any.
    drive_path = config_dir / "levels" / "L0_test" / "drive.yaml"
    drive = yaml.safe_load(drive_path.read_text())
    drive["drive"]["shaping"] = []
    drive_path.write_text(yaml.safe_dump(drive))

    compiler = UniverseCompiler()
    compiled = compiler.compile(config_dir, use_cache=True)
    cached = compiler.compile(config_dir, use_cache=True)

    assert compiled.get_level("L0_test").settings.enabled_affordances == []
    assert cached.get_level("L0_test").settings.enabled_affordances == []
