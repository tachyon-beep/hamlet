"""The selected progress measure and the intrinsic policy belong to training identity."""

from pathlib import Path
from shutil import copytree, ignore_patterns

import pytest
import yaml

from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

LEVEL = "L0_goal"


@pytest.fixture
def pack(tmp_path):
    return copytree(Path("configs/test/terminal_goal"), tmp_path / "pack", ignore=ignore_patterns(".compiled"))


def _change(pack, family, changes):
    path = pack / "levels" / LEVEL / (family + ".yaml")
    data = yaml.safe_load(path.read_text())
    data[family].update(changes)
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def _compile(pack):
    return UniverseCompiler().compile(pack, use_cache=False)


def _scores(pack):
    scores = {
        name: {
            "select": "true",
            "perspective": "actor",
            "source": source,
            "aggregate": {"over": "worlds", "by": "mean"},
            "better": "higher",
            "empty": None,
        }
        for name, source in [
            ("goal", {"terminal": "goal", "stat": "rate"}),
            ("duration", {"episode": "live_transitions", "stat": "final"}),
        ]
    }
    (pack / "measures.yaml").write_text(yaml.safe_dump({"measures": scores}))
    return scores


def test_only_the_selected_measure_gates_resume(pack):
    scores = _scores(pack)
    _change(pack, "level", {"progress_measure": "goal"})
    first = _compile(pack)
    scores["duration"]["better"] = "lower"
    (pack / "measures.yaml").write_text(yaml.safe_dump({"measures": scores}))
    second = _compile(pack)
    assert first.resume_hash_for_level(LEVEL) == second.resume_hash_for_level(LEVEL)
    assert first.get_level(LEVEL).measures_hash != second.get_level(LEVEL).measures_hash
    scores["goal"]["better"] = "lower"
    (pack / "measures.yaml").write_text(yaml.safe_dump({"measures": scores}))
    third = _compile(pack)
    assert second.resume_hash_for_level(LEVEL) != third.resume_hash_for_level(LEVEL)
    cached = CompiledUniverse.from_dict(third.to_dict())
    assert cached.resume_hash_for_level(LEVEL) == third.resume_hash_for_level(LEVEL)
    assert cached.exploration_policy_for_level(LEVEL).progress_better == "lower"


@pytest.mark.parametrize("named", [False, True])
def test_clock_rejects_missing_measure_even_after_level_opt_out(pack, named):
    if named:
        _scores(pack)
        (pack / "levels" / LEVEL / "measures.yaml").write_text("measures: {}\n")
    _change(pack, "level", {"progress_measure": "goal"})
    with pytest.raises(CompilationError, match="progress_measure.*goal"):
        _compile(pack)


def test_learner_owns_curiosity_and_checked_weight(pack):
    bare = _compile(pack)
    curiosity = {
        "strategy": "count_based",
        "weight": "fuel / 4.0",
        "base_weight": 0.5,
        "scope": "per_world",
        "initial_weight": 1.0,
        "count_config": {"quantization_width": 0.1, "max_entries": 24},
    }
    _change(pack, "learner", {"intrinsic": curiosity})
    with_curiosity = _compile(pack)
    level = with_curiosity.get_level(LEVEL)
    assert level.drive_hash == bare.get_level(LEVEL).drive_hash
    assert level.learner_hash != bare.get_level(LEVEL).learner_hash
    assert with_curiosity.resume_hash_for_level(LEVEL) != bare.resume_hash_for_level(LEVEL)
    assert level.reward_program.weight is not None
    cached = CompiledUniverse.from_dict(with_curiosity.to_dict())
    assert cached.exploration_policy_for_level(LEVEL).strategy == "count_based"
    assert cached.get_level(LEVEL).reward_program.weight == level.reward_program.weight
    curiosity["weight"] = "misspelled_fuel"
    _change(pack, "learner", {"intrinsic": curiosity})
    with pytest.raises(CompilationError) as error:
        _compile(pack)
    assert "learner.yaml" in str(error.value) and "misspelled_fuel" in str(error.value)


def test_drive_refuses_dual_ownership(pack):
    _change(pack, "drive", {"intrinsic": {"strategy": "none"}})
    with pytest.raises(CompilationError, match="intrinsic"):
        _compile(pack)


def test_adaptive_policy_requires_a_measure(pack):
    payload = yaml.safe_load(Path("configs/default_curriculum/levels/L0_0_minimal/learner.yaml").read_text())
    _change(pack, "learner", {"intrinsic": payload["learner"]["intrinsic"]})
    with pytest.raises(CompilationError, match="adaptive_rnd.*progress_measure"):
        _compile(pack)


def test_adaptive_floor_cannot_exceed_the_initial_weight(pack):
    _scores(pack)
    _change(pack, "level", {"progress_measure": "goal"})
    source = Path("configs/default_curriculum/levels/L0_0_minimal/learner.yaml")
    config = yaml.safe_load(source.read_text())["learner"]["intrinsic"]
    config["initial_weight"] = config["adaptive_config"]["min_weight"]
    _change(pack, "learner", {"intrinsic": config})
    _compile(pack)
    config["initial_weight"] = 0.0
    _change(pack, "learner", {"intrinsic": config})
    with pytest.raises(CompilationError, match="min_weight.*initial_weight"):
        _compile(pack)


@pytest.mark.parametrize("both", [False, True])
def test_export_refuses_a_progress_measure_diverging_from_training_identity(pack, both):
    _scores(pack)
    _change(pack, "level", {"progress_measure": "duration"})
    compiled = _compile(pack)
    # Simulate a corrupt internal product at the export boundary.
    live = compiled._all_levels[LEVEL]
    live.settings.progress_measure = "goal"
    if both:
        live.family_values["level"].progress_measure = "goal"
    with pytest.raises(ValueError, match="progress_measure|level_hash"):
        compiled.to_dict()
