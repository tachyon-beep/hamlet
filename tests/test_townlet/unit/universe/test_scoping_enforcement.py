"""Required and scoped declarations are enforced independently of filenames."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from townlet.training.checkpoint_utils import attach_universe_metadata, surface_brain_lineage
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError


@pytest.fixture
def config_dir(tmp_path: Path) -> Path:
    source = Path("configs/test/model_config")
    root = tmp_path / "scoping_pack"
    shutil.copytree(source, root)
    # Establish that every failure below isolates the intended declaration change.
    UniverseCompiler().compile(root, use_cache=False)
    return root


def test_missing_required_variables_declaration_rejected(config_dir: Path) -> None:
    """The required variables declaration cannot disappear from a valid pack."""
    (config_dir / "variables.yaml").unlink()

    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(config_dir, use_cache=False)

    assert len(caught.value.issues) == 1, str(caught.value)
    issue = caught.value.issues[0]
    assert issue.code == ErrorCode.DECLARATION_MISSING
    assert issue.message == "Missing required variables declaration"
    assert issue.location == f"{config_dir}:1"


def test_item_free_pack_supports_absent_optional_item_catalog(config_dir: Path) -> None:
    """No item catalog is needed to construct a deliberately item-free world."""
    (config_dir / "items.yaml").unlink()

    compiled = UniverseCompiler().compile(config_dir, use_cache=False)

    assert compiled.items_catalog is None
    env = create_world_environment(compiled, level="L0_test", worlds=("item-free",), device="cpu")
    observation, _ = start_manual_episode(env)
    assert observation.shape == (1, env.observation_dim)
    assert env.item_manager is None


@pytest.mark.parametrize("family", ["variables", "effects", "items", "stratum"])
def test_level_scoped_shared_declarations_rejected(config_dir: Path, family: str) -> None:
    """Complete shared catalogs remain pack scoped in arbitrarily named documents."""
    level_dir = config_dir / "levels" / "L0_test" / "catalogs"
    level_dir.mkdir()
    misplaced_path = level_dir / "shared.yml"
    shutil.copyfile(config_dir / f"{family}.yaml", misplaced_path)

    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(config_dir, use_cache=False)

    assert len(caught.value.issues) == 1, str(caught.value)
    issue = caught.value.issues[0]
    assert issue.code == ErrorCode.DECLARATION_SCOPE
    assert f"{family} declaration is not allowed at level scope" in issue.message
    assert issue.location == f"{misplaced_path}:1"


def test_pack_families_supply_only_levels_without_a_replacement(config_dir: Path) -> None:
    compiler = UniverseCompiler()
    original = compiler.compile(config_dir, use_cache=False)
    level_dir = config_dir / "levels/L0_test"
    other_level = config_dir / "levels/L1_override"
    shutil.copytree(level_dir, other_level)
    defaults = config_dir / "mechanics"
    defaults.mkdir()
    for family in ("rules", "arena", "drive"):
        (level_dir / f"{family}.yaml").rename(defaults / f"{family}.yml")
    for family in ("arena", "drive"):
        (other_level / f"{family}.yaml").unlink()
    drive = other_level / "drive.yml"
    override_drive = yaml.safe_load((defaults / "drive.yml").read_text())
    override_drive["drive"]["shaping"].append(
        {"weight": "1.0", "eligibility": "continuing", "id": "override_only", "kind": "step", "when": "true", "value": "0.0"}
    )
    drive.write_text(yaml.safe_dump(override_drive))
    pack_drive = defaults / "drive.yml"
    default_drive = yaml.safe_load(pack_drive.read_text())
    default_drive["drive"]["shaping"].append(
        {"weight": "1.0", "eligibility": "continuing", "id": "pack_only", "kind": "step", "when": "true", "value": "0.0"}
    )
    pack_drive.write_text(yaml.safe_dump(default_drive))

    compiled = compiler.compile(config_dir, use_cache=False)
    inherited = compiled.get_level("L0_test")
    override = compiled.get_level("L1_override")
    for family in ("rules", "arena"):
        key = f"{family}_hash"
        assert inherited.family_hashes[key] == original.get_level("L0_test").family_hashes[key]
    inherited_ids = {term.id for term in inherited.drive.shaping}
    override_ids = {term.id for term in override.drive.shaping}
    assert "pack_only" in inherited_ids and "override_only" not in inherited_ids
    assert "override_only" in override_ids
    assert "pack_only" not in override_ids
    encoded = compiled.to_dict()
    assert CompiledUniverse.from_dict(encoded).to_dict() == encoded


def test_pack_fields_do_not_complete_a_partial_level_declaration(config_dir: Path) -> None:
    level_rules = config_dir / "levels/L0_test/rules.yaml"
    shutil.copyfile(level_rules, config_dir / "rules.yaml")
    partial = yaml.safe_load(level_rules.read_text())
    del partial["rules"]["rules"]
    level_rules.write_text(yaml.safe_dump(partial))

    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(config_dir, use_cache=False)

    (issue,) = caught.value.issues
    assert issue.location == f"{level_rules}:1"
    assert "rules" in issue.message and "Field required" in issue.message


def test_pack_default_catalog_duplicates_name_both_wrappers(config_dir: Path) -> None:
    level = config_dir / "levels/L0_test"
    first = level.joinpath("rules.yaml").rename(config_dir / "a.yaml")
    first_line = first.read_text().splitlines().index("rules:") + 1
    second = config_dir / "b.yml"
    second.write_text("\n# Even disjoint catalog fragments collide at pack scope.\nrules:\n  rules: []\n")

    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(config_dir, use_cache=False)

    (issue,) = caught.value.issues
    assert issue.code == ErrorCode.DECLARATION_COLLISION
    assert issue.location == f"{second}:3"
    assert f"{first}:{first_line}" in issue.message


def test_run_is_level_only(config_dir: Path) -> None:
    pack_run = config_dir / "run.yml"
    pack_run.write_text("\n" + (config_dir / "levels/L0_test/run.yaml").read_text())

    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(config_dir, use_cache=False)

    (issue,) = caught.value.issues
    assert issue.code == ErrorCode.DECLARATION_SCOPE
    assert issue.location == f"{pack_run}:2"
    assert "run declaration is not allowed at pack scope" in issue.message


def test_pack_default_semantic_error_points_to_pack_file(config_dir: Path) -> None:
    pack_rules = (config_dir / "levels/L0_test/rules.yaml").rename(config_dir / "shared.yml")
    source = pack_rules.read_text()
    source += "  - id: stray\n    phase: tick\n    priority: null\n    condition: null\n    writes:\n"
    source += (
        "    - {variable_id: unknown_meter, expression: '0.0', composition: overwrite, "
        "condition: null, clamp: null, phase: null, priority: null, telemetry_label: null}\n"
    )
    pack_rules.write_text(source)
    line = next(number for number, text in enumerate(source.splitlines(), 1) if "id: stray" in text)

    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(config_dir, use_cache=False)

    assert any(issue.location == f"{pack_rules}:{line}" and "unknown_meter" in issue.message for issue in caught.value.issues)


def test_brain_need_not_have_a_pack_baseline(config_dir: Path) -> None:
    (config_dir / "brain.yaml").rename(config_dir / "levels/L0_test/brain.yml")

    compiled = UniverseCompiler().compile(config_dir, use_cache=False)

    encoded = compiled.to_dict()
    restored = CompiledUniverse.from_dict(encoded)
    assert restored.to_dict() == encoded
    for result in (compiled, restored):
        assert result.pack_brain is None
        assert result.pack_brain_hash is None
        assert result.get_level("L0_test").brain == compiled.get_level("L0_test").brain
        assert result.get_level("L0_test").brain_hash is not None
        assert result.get_level("L0_test").brain_replaced
    checkpoint: dict = {}
    attach_universe_metadata(checkpoint, compiled, "L0_test")
    assert checkpoint["pack_brain_hash"] is None
    surface_brain_lineage(checkpoint)
