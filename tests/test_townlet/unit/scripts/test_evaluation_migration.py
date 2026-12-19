"""The shared schema migration discovers evaluation settings by wrapper."""

from pathlib import Path

import yaml

from scripts.migration_0_2_1 import migrate


def test_migrate_held_out_worlds_and_declared_baselines_by_scope(tmp_path: Path):
    pack = tmp_path / "original"
    for name, action in [("left", "WAIT"), ("right", "HOLD")]:
        directory = pack / "levels" / name
        directory.mkdir(parents=True)
        (directory / "controls.yml").write_text(
            f"level: {{enabled_actions: {{custom: [{action}]}}}}\n---\nevaluation: {{seed: 14}} # level view\n"
        )
    (pack / "settings.yml").write_text("experiment: {version: '1.0'}\n")
    target = tmp_path / "converted"
    migrate(pack, target)
    assert yaml.safe_load((target / "evaluation.yaml").read_text()) == {"evaluation_worlds": {"world_ids": ["eval0", "eval1"]}}
    for name in ("left", "right"):
        controls = (target / "levels" / name / "controls.yml").read_text()
        assert "# level view" in controls
        _, view = yaml.safe_load_all(controls)
        expected = {"random": {"kind": "uniform_legal"}}
        if name == "left":
            expected["wait"] = {"kind": "constant", "action": "WAIT"}
        assert view["evaluation"] == {"seed": 14, "baselines": expected}
    second = tmp_path / "second"
    migrate(target, second)
    assert {p.relative_to(target): p.read_bytes() for p in target.rglob("*.y*ml")} == {
        p.relative_to(second): p.read_bytes() for p in second.rglob("*.y*ml")
    }


def test_migration_preserves_existing_pack_worlds_and_baselines(tmp_path):
    root = tmp_path / "pack"
    (root / "levels" / "L0").mkdir(parents=True)
    worlds = "evaluation_worlds: {world_ids: [a, b, c]}\n"
    (root / "declared.yml").write_text(worlds)
    settings = "evaluation: {seed: 10, baselines: {}}\n"
    (root / "evaluation.yaml").write_text(settings)
    migrate(root, tmp_path / "converted")
    assert (tmp_path / "converted" / "evaluation.yaml").read_text() == settings
    assert (tmp_path / "converted" / "declared.yml").read_text() == worlds


def test_pack_protocol_only_checks_levels_that_inherit_it(tmp_path):
    root = tmp_path / "pack"
    for name, action in [("inherits", "WAIT"), ("own", "HOLD")]:
        directory = root / "levels" / name
        directory.mkdir(parents=True)
        (directory / "level.yaml").write_text(f"level: {{enabled_actions: {{custom: [{action}]}}}}\n")
    (root / "evaluation.yaml").write_text("evaluation: {seed: 10} # pack protocol\n")
    (root / "levels/own/view.yml").write_text("evaluation: {seed: 20}\n")
    target = tmp_path / "converted"
    migrate(root, target)
    common = (target / "evaluation.yaml").read_text()
    assert "# pack protocol" in common
    pack = yaml.safe_load(common)
    assert pack["evaluation_worlds"] == {"world_ids": ["eval0", "eval1"]}
    assert set(pack["evaluation"]["baselines"]) == {"random", "wait"}
    own = yaml.safe_load((target / "levels/own/view.yml").read_text())
    assert set(own["evaluation"]["baselines"]) == {"random"}


def test_roster_transport_does_not_collide_with_existing_directories_or_files(tmp_path):
    root = tmp_path / "pack"
    (root / "levels" / "L0").mkdir(parents=True)
    folder = root / "evaluation.yaml"
    folder.mkdir()
    (folder / "protocol.yml").write_text("evaluation: {seed: 14}\n")
    occupied = "experiment: {version: '1.0'}\n"
    (root / "evaluation_worlds.yaml").write_text(occupied)
    converted = tmp_path / "converted"
    migrate(root, converted)
    assert (converted / "evaluation_worlds.yaml").read_text() == occupied
    protocol = yaml.safe_load((converted / "evaluation.yaml" / "protocol.yml").read_text())
    assert protocol["evaluation"]["baselines"] == {"random": {"kind": "uniform_legal"}}
    documents = [yaml.safe_load(p.read_text()) for p in converted.rglob("*.y*ml") if p.is_file()]
    assert [doc["evaluation_worlds"] for doc in documents if "evaluation_worlds" in doc] == [{"world_ids": ["eval0", "eval1"]}]
