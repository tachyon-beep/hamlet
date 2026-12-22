"""The shared migrator must resolve both inherited and level-specific settings."""

from pathlib import Path
from shutil import copytree, ignore_patterns

import pytest
import yaml

from scripts.migration_0_2_1 import migrate
from townlet.universe.compiler import UniverseCompiler


def _legacy(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    for level, limit in (("A", 50), ("B", 21), ("C", 200)):
        path = source / "levels" / level
        path.mkdir(parents=True)
        (path / "level.yaml").write_text(f"level: {{episode: {{time_limit: {limit}}}}}\n")
    (source / "pack.yaml").write_text(
        "learner: {loss: {type: mse}}  # keep this comment\n"
        "---\n"
        "drive:\n  extrinsic: []\n  intrinsic:\n"
        "    strategy: adaptive_rnd\n"
        "    adaptive_config: {min_survival_fraction: 0.4, survival_window: 7, threshold: 1.0}\n"
        "  shaping: []\n"
    )
    (source / "levels/C/drive.yaml").write_text("drive: {extrinsic: [], shaping: [], intrinsic: {strategy: none}}\n")
    return source


def test_migration_resolves_each_level_before_moving_the_strategy(tmp_path):
    source = _legacy(tmp_path)
    pack, repeated = tmp_path / "out", tmp_path / "again"
    migrate(source, pack)
    text = (pack / "pack.yaml").read_text()
    assert "# keep this comment" in text
    learner, drive = yaml.safe_load_all(text)
    assert drive == {"drive": {"delivery": "combined", "novelty": "continuing", "extrinsic": [], "shaping": []}}
    for name, target in (("A", 20), ("B", 8), ("C", None)):
        level = pack / "levels" / name
        settings = yaml.safe_load((level / "level.yaml").read_text())["level"]
        path = level / "learner.yaml"
        actual = (yaml.safe_load(path.read_text()) if path.exists() else learner)["learner"]
        assert actual["loss"] == {"type": "mse"}
        assert actual["reward_transform"] == {"type": "none"}
        if target is None:
            assert settings["progress_measure"] is None
            assert actual["intrinsic"] == {"strategy": "none"}
            assert "intrinsic" not in yaml.safe_load((level / "drive.yaml").read_text())["drive"]
        else:
            assert settings["progress_measure"] == "episode_length"
            measure = yaml.safe_load((level / "measures.yaml").read_text())["measures"]["episode_length"]
            assert measure["source"] == {"episode": "live_transitions", "stat": "final"}
            assert (measure["select"], measure["perspective"], measure["better"]) == ("true", "actor", "higher")
            assert actual["intrinsic"]["adaptive_config"] == {"target": target, "measure_window": 7, "threshold": 1.0}
    migrate(pack, repeated)
    assert {f.relative_to(pack): f.read_bytes() for f in pack.rglob("*.yaml")} == {
        f.relative_to(repeated): f.read_bytes() for f in repeated.rglob("*.yaml")
    }


def test_migration_refuses_conflicting_ownership_without_publishing(tmp_path):
    source = _legacy(tmp_path)
    path = source / "pack.yaml"
    path.write_text(path.read_text().replace("learner: {", "learner: {intrinsic: {strategy: none}, "))
    with pytest.raises(ValueError, match="intrinsic"):
        migrate(source, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_l2_learner_template_inherits_the_benchmarked_levels_effective_strategy(tmp_path):
    configs = tmp_path / "configs"
    configs.mkdir()
    pack = _legacy(tmp_path).rename(configs / "default_curriculum")
    (pack / "levels/B").rename(pack / "levels/L2_partial_observability")
    text = (
        (pack / "pack.yaml")
        .read_text()
        .replace("    strategy: adaptive_rnd", "    strategy: adaptive_rnd\n    weight: 'simplex_noise(1.0)'")
    )
    (pack / "pack.yaml").write_text(text)
    template = Path("benchmarks/l2_token_regression/learner_templates/token_recurrent.yaml")
    (configs / template.parent).mkdir(parents=True)
    (configs / template).write_text("# keep recurrent learner\nlearner: {replay: {type: sequential_uniform}}\n")
    dest = tmp_path / "dest"
    migrate(configs, dest)
    result = (dest / template).read_text()
    assert result.startswith("# keep recurrent learner")
    learner = yaml.safe_load(result)["learner"]
    assert learner["replay"]["type"] == "sequential_uniform"
    assert learner["intrinsic"]["adaptive_config"]["target"] == 8
    assert learner["intrinsic"]["weight"] == "perlin_noise(1.0)"
    assert learner["reward_transform"] == {"type": "none"}
    migrate(dest, tmp_path / "twice")
    assert (tmp_path / "twice" / template).read_text() == result


def _old_weight(tmp_path: Path, weight: str) -> Path:
    src = copytree("configs/test/action_masking", tmp_path / "in", ignore=ignore_patterns(".compiled"))
    level = src / "levels/L0_masking"

    def load(name):
        return yaml.safe_load((level / (name + ".yaml")).read_text())[name]

    learner, settings, drive = load("learner"), load("level"), load("drive")
    learner.pop("reward_transform")
    drive["intrinsic"] = learner.pop("intrinsic")
    drive["intrinsic"]["weight"] = weight
    adaptive = drive["intrinsic"]["adaptive_config"]
    adaptive.pop("target")
    adaptive.update(survival_window=adaptive.pop("measure_window"), min_survival_fraction=0.3)
    settings.pop("progress_measure")
    (level / "measures.yaml").unlink()
    for family, data in (("level", settings), ("learner", learner), ("drive", drive)):
        (level / (family + ".yaml")).write_text(yaml.safe_dump({family: data}, sort_keys=False))
    return src


@pytest.mark.parametrize("period", [24, 25])
def test_migration_checks_old_window_period_on_the_moved_weight(tmp_path, period):
    src = _old_weight(tmp_path, f"where(time_in_window(tick, 9, 17, {period}), 1.0, 0.0)")
    dst = tmp_path / "converted"
    if period == 25:
        with pytest.raises(ValueError, match="day_length"):
            migrate(src, dst)
        assert not dst.exists()
        return
    migrate(src, dst)
    compiled = UniverseCompiler().compile(dst, use_cache=False, write_cache=False)
    assert compiled.get_level("L0_masking").learner.intrinsic.weight == "where(time_in_window(tick, 9, 17), 1.0, 0.0)"


def test_moved_curiosity_preserves_unrelated_transports_and_quoted_limits(tmp_path):
    src = _legacy(tmp_path)
    scope = src / "levels/B"
    (scope / "level.yaml").rename(scope / "learner.yaml")
    (scope / "measures.yaml").mkdir()
    path = scope / "learner.yaml"
    path.write_text(path.read_text().replace("21", "'21'"))
    dst = tmp_path / "converted"
    migrate(src, dst)
    scope = dst / "levels/B"
    assert (scope / "measures.yaml").is_dir()
    assert yaml.safe_load((scope / "measures_1.yaml").read_text())["measures"]["episode_length"]["better"] == "higher"
    assert yaml.safe_load((scope / "learner.yaml").read_text())["level"]["episode"] == {"time_limit": "21"}
    assert yaml.safe_load((scope / "learner_1.yaml").read_text())["learner"]["intrinsic"]["adaptive_config"]["target"] == 8


def test_aliased_intrinsic_key_must_never_swallow_a_reward_term(tmp_path):
    src = _legacy(tmp_path)
    doc = src / "pack.yaml"
    doc.write_text(
        doc.read_text().replace(
            "  extrinsic: []\n  intrinsic:",
            """  extrinsic:
  - id: &key intrinsic
    kind: step
    when: 'true'
    value: '0.25'
  *key :""",
        )
    )
    _, drive = yaml.safe_load_all(doc.read_text())
    assert drive["drive"]["extrinsic"][0]["value"] == "0.25"
    dst = tmp_path / "converted"
    with pytest.raises(ValueError, match="intrinsic"):
        migrate(src, dst)
    assert not dst.exists()


@pytest.mark.parametrize("ambiguous", [False, True])
def test_shadowed_learner_can_take_only_an_unambiguous_policy(tmp_path, ambiguous):
    src = _legacy(tmp_path)
    (src / "pack.yaml").write_text("learner: {loss: {type: mse}}\n")
    for path in (src / "levels").iterdir():
        (path / "learner.yaml").write_text("learner: {loss: {type: smooth_l1}}\n")
        strategy = {"strategy": "none"}
        if ambiguous and path.name == "B":
            strategy = {"strategy": "rnd"}
        (path / "drive.yaml").write_text(yaml.safe_dump({"drive": {"intrinsic": strategy, "extrinsic": [], "shaping": []}}))
    dest = tmp_path / "converted"
    if ambiguous:
        with pytest.raises(ValueError, match="unused pack learner"):
            migrate(src, dest)
        assert not dest.exists()
    else:
        migrate(src, dest)
        learner = yaml.safe_load((dest / "pack.yaml").read_text())["learner"]
        assert learner["intrinsic"] == {"strategy": "none"}
        assert learner["loss"] == {"type": "mse"}


@pytest.mark.parametrize(
    ("intrinsic", "field"),
    [({}, "intrinsic.strategy"), ({"strategy": "adaptive_rnd", "adaptive_config": "missing"}, "adaptive_config")],
)
def test_incomplete_legacy_policy_refuses_with_its_source_path(tmp_path, intrinsic, field):
    src = _legacy(tmp_path)
    path = src / "levels/C/drive.yaml"
    path.write_text(yaml.safe_dump({"drive": {"extrinsic": [], "shaping": [], "intrinsic": intrinsic}}))
    dest = tmp_path / "out"
    with pytest.raises(ValueError, match=f"drive.yaml.*{field}"):
        migrate(src, dest)
    assert not dest.exists()
