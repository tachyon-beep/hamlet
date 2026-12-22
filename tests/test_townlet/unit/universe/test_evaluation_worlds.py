"""An experiment owns one ordered evaluation roster independent of every training run."""

import json
from pathlib import Path
from shutil import copytree, ignore_patterns

import pytest
import yaml

from townlet.config.evaluation_config import EvaluationConfig
from townlet.identity import identity
from townlet.universe.__main__ import main
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

LEVEL = "L0_goal"


@pytest.fixture
def pack(tmp_path: Path) -> Path:
    return copytree("configs/test/terminal_goal", tmp_path / "pack", ignore=ignore_patterns(".compiled"))


def declare(pack: Path, ids: list[object]) -> None:
    (pack / "evaluation.yaml").write_text(yaml.safe_dump({"evaluation_worlds": {"world_ids": ids}}))


def test_roster_is_required_once_at_pack_scope(pack):
    (pack / "evaluation.yaml").unlink(missing_ok=True)
    with pytest.raises(CompilationError, match="evaluation_worlds"):
        UniverseCompiler().compile(pack)
    declare(pack, ["first"])
    declare(pack / "levels" / LEVEL, ["local"])
    with pytest.raises(CompilationError, match="evaluation_worlds declaration is not allowed at level"):
        UniverseCompiler().compile(pack)


@pytest.mark.parametrize("ids", [[], ["a", "a"], [""], ["  "], [4], [None], [False]])
def test_refuses_empty_duplicate_or_non_string_world_ids(pack, ids):
    declare(pack, ids)
    with pytest.raises(CompilationError, match="world_ids"):
        UniverseCompiler().compile(pack)


def test_overlap_with_another_levels_training_roster_is_located(pack):
    other = copytree(pack / "levels" / LEVEL, pack / "levels" / "other")
    run = other / "run.yaml"
    doc = yaml.safe_load(run.read_text())
    doc["run"]["identity"]["worlds"] = 3
    run.write_text(yaml.safe_dump(doc))
    declare(pack, ["allowed", "w2"])
    with pytest.raises(CompilationError) as error:
        UniverseCompiler().compile(pack)
    message = str(error.value)
    assert all(part in message for part in ("w2", "other", "evaluation.yaml:", "run.yaml:", "overlap")), message


def test_validation_checks_exact_overlap_without_materialising_training_lanes(pack, monkeypatch):
    def refuse_expansion(count):
        pytest.fail(f"Constructed {count} lane IDs for a validation-only operation")

    monkeypatch.setattr("townlet.config.run_config._training_roster", refuse_expansion)
    declare(pack, ["w1", "w00", "W0", "w٠", "0", "w" + "9" * 5000])
    product = UniverseCompiler().compile(pack, write_cache=False)
    CompiledUniverse.from_dict(product.to_dict())
    declare(pack, ["w0"])
    with pytest.raises(CompilationError, match="overlap"):
        UniverseCompiler().compile(pack, write_cache=False)


def test_holdout_order_roundtrips_is_inspectable_and_does_not_gate_resume(pack, capsys):
    declare(pack, ["z", "a"])
    first = UniverseCompiler().compile(pack)
    cached = CompiledUniverse.from_dict(first.to_dict())
    assert cached.evaluation_worlds.world_ids == ("z", "a")
    assert main(["inspect", str(pack), "--level", LEVEL, "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["evaluation_worlds"]["world_ids"] == ["z", "a"]
    assert payload["world_roster"]["world_ids"] == ["w0"]
    declare(pack, ["a", "z"])
    second = UniverseCompiler().compile(pack)
    assert second.evaluation_worlds_hash != cached.evaluation_worlds_hash
    assert second.resume_hash_for_level(LEVEL) == first.resume_hash_for_level(LEVEL)


@pytest.mark.parametrize("action", ["ADVANCE", "BAD_LABEL"])
def test_constant_requires_a_known_enabled_canonical_action(pack, action):
    level_dir = pack / "levels" / LEVEL
    path = level_dir / "level.yaml"
    settings = yaml.safe_load(path.read_text())
    settings["level"]["enabled_actions"]["custom"] = ["WAIT"]
    path.write_text(yaml.safe_dump(settings))
    path = level_dir / "evaluation.yaml"
    evaluation = yaml.safe_load(path.read_text())
    evaluation["evaluation"]["baselines"] = {"march": {"kind": "constant", "action": action}}
    path.write_text(yaml.safe_dump(evaluation))
    with pytest.raises(CompilationError) as error:
        UniverseCompiler().compile(pack)
    message = str(error.value)
    assert all(part in message for part in (action, "march", "enabled", "evaluation.yaml:")), message


def test_rehydration_rechecks_overlap_and_baseline_enablement(pack):
    compiled = UniverseCompiler().compile(pack)
    payload = compiled.to_dict()
    payload["evaluation_worlds"]["world_ids"][0] = "w0"
    with pytest.raises(ValueError, match="EVALUATION_WORLD_OVERLAP"):
        CompiledUniverse.from_dict(payload)
    payload = compiled.to_dict()
    level = payload["all_levels"][LEVEL]
    level["evaluation"]["baselines"]["wait"]["action"] = "UNKNOWN"
    with pytest.raises(CompilationError, match="EVALUATION_BASELINE_ACTION"):
        CompiledUniverse.from_dict(payload)


def test_rehydration_refuses_a_rehashed_protocol_with_the_training_seed(pack):
    payload = UniverseCompiler().compile(pack).to_dict()
    level = payload["all_levels"][LEVEL]
    level["evaluation"]["seed"] = level["run"]["identity"]["seed"]
    level["evaluation_hash"] = identity(EvaluationConfig.model_validate(level["evaluation"]))
    with pytest.raises(ValueError, match="EVALUATION_TRAINING_SEED_COLLISION"):
        CompiledUniverse.from_dict(payload)


def test_authored_evaluation_seed_must_fit_the_generator(pack):
    path = pack / "levels" / LEVEL / "evaluation.yaml"
    protocol = yaml.safe_load(path.read_text())
    protocol["evaluation"]["seed"] = 2**64 - 1
    path.write_text(yaml.safe_dump(protocol))
    assert UniverseCompiler().compile(pack).get_level(LEVEL).evaluation.seed == 2**64 - 1
    protocol["evaluation"]["seed"] += 1
    path.write_text(yaml.safe_dump(protocol))
    with pytest.raises(CompilationError, match="less than or equal"):
        UniverseCompiler().compile(pack)
