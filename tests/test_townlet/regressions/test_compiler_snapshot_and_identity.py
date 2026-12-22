"""CPU regressions for cache provenance and per-level execution identity."""

import shutil

import pytest
import yaml

from townlet.config.world_roster import WorldRosterDeclaration
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError
from townlet.universe.families import HashContext, artifact_hash_fields
from townlet.universe.stages import CompilationStage

LEVEL = "L0_test"


def test_author_save_after_parse_cannot_publish_a_falsely_fresh_artifact(tmp_path, monkeypatch):
    pack = tmp_path / "pack"
    shutil.copytree("configs/test/episode_lanes", pack, ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "levels" / LEVEL / "level.yaml"
    data = yaml.safe_load(path.read_text())
    before = data["level"]["episode"]["time_limit"]
    compiler = UniverseCompiler()
    original = compiler._log_stage

    def save_after_parse(stage):
        original(stage)
        if stage == CompilationStage.LIMITS:
            data["level"]["episode"]["time_limit"] = before + 1
            path.write_text(yaml.safe_dump(data, sort_keys=False))

    monkeypatch.setattr(compiler, "_log_stage", save_after_parse)
    with pytest.raises(CompilationError, match="changed"):
        compiler.compile(pack, use_cache=True)
    assert not list((pack / ".compiled").glob("universe-*.msgpack"))
    compiler = UniverseCompiler()
    for _ in range(2):
        current = compiler.compile(pack, use_cache=True)
        assert current.get_level(LEVEL).settings.episode.time_limit == before + 1
        assert compiler.cache_staleness(current, pack) == []


def test_world_identity_uses_the_requested_levels_training_and_brain(tmp_path):
    pack = tmp_path / "pack"
    shutil.copytree("configs/test/model_config", pack, ignore=shutil.ignore_patterns(".compiled"))
    levels = pack / "levels"
    second = "L1_long"
    third = "L2_brain"
    shutil.copytree(levels / LEVEL, levels / second)
    training_path = levels / second / "level.yaml"
    data = yaml.safe_load(training_path.read_text())
    data["level"]["episode"]["time_limit"] += 1
    training_path.write_text(yaml.safe_dump(data))
    shutil.copytree(levels / LEVEL, levels / third)
    brain = yaml.safe_load((pack / "brain.yaml").read_text())["brain"]
    brain["encoder"]["hidden"] = [64, 64]
    (levels / third / "brain.yaml").write_text(yaml.safe_dump({"brain": brain}))
    roster = WorldRosterDeclaration(("alpha",))

    def identity(artifact, level):
        env = VectorizedHamletEnv.from_universe(
            artifact, num_agents=1, level_name=level, device="cpu", world_roster=roster, lane_world_ids=roster.world_ids, training_seed=42
        )
        return env.semantic_execution_identity

    compiler = UniverseCompiler()
    names = (LEVEL, second, third)
    cold = compiler.compile(pack, use_cache=True)
    expected = {name: identity(cold, name) for name in names}
    assert len(set(expected.values())) == len(names)
    warm = compiler.compile(pack, use_cache=True)
    for artifact in (cold, warm, warm.clone()):
        assert {level: identity(artifact, level) for level in names} == expected


def test_affordance_hash_matches_existing_checkpoints() -> None:
    # The same declaration must retain its checkpoint stamp across a Python class rename.
    family = dict(artifact_hash_fields(level=True))["affordances_hash"]
    declaration = family.schema.model_validate({"version": "1.0", "traits": {}, "affordances": []})
    stamp = family.hash(declaration, HashContext({}, {}, LEVEL, None, {}), level=True)
    assert stamp == "09c999a81d686b9b503c3bef522259e914716c8a8e84684f61fc3a59efb5c66f"
