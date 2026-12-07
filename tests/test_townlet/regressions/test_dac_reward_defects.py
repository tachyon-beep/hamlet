"""Reward-system (drive) defects, each pinned through the real compile -> environment path.

Every pack here is the shipped test pack with one authored change; expected values are
hand-computed from the authored numbers.
"""

from __future__ import annotations

import math
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet._fixtures.declaration_docs import editable_level_document_path
from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode, walk_to_affordances
from tests.test_townlet.regressions.fixtures.replay_config import author_recurrent_pack, prioritize_level
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

LEVEL = "L0_test"
SOURCE_PACK = Path(__file__).resolve().parents[3] / "configs" / "test" / "model_config"

Edit = Callable[[dict[str, Any]], None]


def _constant_drive(drive: dict[str, Any], base_reward: float = 1.0) -> None:
    """Reduce the drive to a constant extrinsic reward: no meter terms, curiosity or shaping."""
    drive["modifiers"] = {}
    drive["extrinsic"] = {
        "type": "constant_base_with_shaped_bonus",
        "base_reward": base_reward,
        "bar_bonuses": [],
        "variable_bonuses": [],
        "apply_modifiers": [],
    }
    drive["intrinsic"] = {"strategy": "none"}
    drive["shaping"] = []


def _pack(tmp_path: Path, *, drive: Edit | None = None, variables: Edit | None = None, curriculum: Edit | None = None) -> Path:
    pack = tmp_path / "pack"
    shutil.copytree(SOURCE_PACK, pack, ignore=shutil.ignore_patterns(".compiled"))
    for path, key, edit in (
        (pack / "levels" / LEVEL / "drive.yaml", "drive", drive),
        (pack / "variables.yaml", "variables", variables),
        (pack / "levels" / LEVEL / "curriculum.yaml", "curriculum", curriculum),
    ):
        if edit is not None:
            document = yaml.safe_load(path.read_text())
            edit(document[key])
            path.write_text(yaml.safe_dump(document, sort_keys=False))
    return pack


def _start(pack: Path, worlds: int = 1):
    universe = UniverseCompiler().compile(pack, primary_level=LEVEL, use_cache=False)
    return start_vector_action_episode(universe, level=LEVEL, worlds=tuple(f"w{i}" for i in range(worlds)))


def _act(env, step, name: str):
    return step(torch.full((env.num_agents,), env.action_ids[name], dtype=torch.long, device=env.device))


def _refusal(pack: Path) -> str:
    with pytest.raises(CompilationError) as refusal:
        UniverseCompiler().compile(pack, primary_level=LEVEL, use_cache=False)
    return str(refusal.value)


def _engine_scalar(variable_id: str, initial_value: float) -> dict[str, Any]:
    return {
        "id": variable_id,
        "readable_by": ["engine"],
        "writable_by": ["engine"],
        "scope": "agent",
        "type": "scalar",
        "lifetime": "episode",
        "semantic_type": "custom",
        "exposed_to": [],
        "initial_value": initial_value,
        "description": "constant reward input",
    }


@pytest.mark.parametrize(
    ("value", "expected"),
    [(-0.5, 2.0), (0.25, 2.0), (0.5, 7.0), (1.5, 7.0)],
    ids=["below-lowest", "inside-lowest", "inside-top", "above-top"],
)
def test_modifier_value_outside_its_ranges_takes_the_nearest_range(tmp_path: Path, value: float, expected: float) -> None:
    """Ranges [0, 0.5) -> x2 and [0.5, 1] -> x7 on a base of 1.0: below 0 is the lowest range, above 1 the top."""

    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d)
        d["modifiers"] = {
            "level": {
                "variable": "level",
                "ranges": [
                    {"name": "low", "min": 0.0, "max": 0.5, "multiplier": 2.0},
                    {"name": "high", "min": 0.5, "max": 1.0, "multiplier": 7.0},
                ],
            }
        }
        d["extrinsic"]["apply_modifiers"] = ["level"]

    pack = _pack(tmp_path, drive=drive, variables=lambda v: v["declarations"].append(_engine_scalar("level", value)))
    env, step = _start(pack)
    assert _act(env, step, "WAIT").rewards.tolist() == [expected]


def test_streak_bonus_stops_on_a_tick_without_the_interaction(tmp_path: Path) -> None:
    """A SLEEP streak of 1 pays 1.0 on the SLEEP tick and nothing on the WAIT tick that breaks it."""

    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d, base_reward=0.0)
        d["shaping"] = [{"type": "streak_bonus", "weight": 1.0, "affordance": "SLEEP", "min_streak": 1}]

    env, step = _start(_pack(tmp_path, drive=drive))
    walk_to_affordances(env, step, ("SLEEP",))
    assert _act(env, step, "INTERACT").info["reward_components"]["shaping"].tolist() == [1.0]
    assert _act(env, step, "WAIT").info["reward_components"]["shaping"].tolist() == [0.0]
    assert _act(env, step, "INTERACT").info["reward_components"]["shaping"].tolist() == [1.0]
    assert env._get_affordance_streaks()["SLEEP"].tolist() == [1]


@pytest.mark.parametrize(
    "bonus",
    [
        {"type": "approach_reward", "weight": 1.0, "target_affordance": "SLEEP", "max_distance": 4.0},
        {"type": "completion_bonus", "weight": 1.0, "affordance": "SLEEP"},
        {"type": "streak_bonus", "weight": 1.0, "affordance": "SLEEP", "min_streak": 1},
    ],
    ids=lambda bonus: bonus["type"],
)
def test_shaping_on_an_affordance_the_level_does_not_deploy_is_refused(tmp_path: Path, bonus: dict[str, Any]) -> None:
    """SLEEP is in the pack vocabulary but not in this level's enabled_affordances: the bonus could never pay."""

    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d)
        d["shaping"] = [bonus]

    pack = _pack(tmp_path, drive=drive)
    training_path = pack / "levels" / LEVEL / "curriculum.yaml"
    training = yaml.safe_load(training_path.read_text())
    training["curriculum"]["enabled_affordances"].remove("SLEEP")
    training_path.write_text(yaml.safe_dump(training, sort_keys=False))
    arena_path = training_path.with_name("arena.yaml")
    arena = yaml.safe_load(arena_path.read_text())
    del arena["arena"]["placement"]["affordances"]["SLEEP"]
    arena_path.write_text(yaml.safe_dump(arena, sort_keys=False))

    message = _refusal(pack)
    assert "DAC-REF-017" in message
    assert "'SLEEP', which this level does not deploy" in message


def test_timing_bonus_on_a_level_without_a_clock_is_refused(tmp_path: Path) -> None:
    """L0_test declares active_temporal: false, so no hour ever reaches the timing bonus."""

    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d)
        d["shaping"] = [
            {
                "type": "timing_bonus",
                "weight": 1.0,
                "time_ranges": [{"start_hour": 0, "end_hour": 23, "affordance": "SLEEP", "multiplier": 2.0}],
            }
        ]

    message = _refusal(_pack(tmp_path, drive=drive))
    assert "DAC-REF-018" in message
    assert "no active temporal mechanics" in message


@pytest.mark.parametrize(
    ("base_reward", "composition", "expected"),
    [
        (5.0, {"normalize": False, "clip": {"min": -1.0, "max": 2.0}}, 2.0),
        (-5.0, {"normalize": False, "clip": {"min": -1.0, "max": 2.0}}, -1.0),
        (0.5, {"normalize": True, "clip": None}, 0.46211716),  # tanh(0.5)
        (5.0, {"normalize": True, "clip": {"min": -0.5, "max": 0.5}}, 0.5),  # tanh(5) = 0.9999 then clipped
        (5.0, {"normalize": False, "clip": None}, 5.0),
    ],
    ids=["clip-max", "clip-min", "normalize", "normalize-then-clip", "identity"],
)
def test_composition_normalizes_then_clips_the_total(
    tmp_path: Path, base_reward: float, composition: dict[str, Any], expected: float
) -> None:
    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d, base_reward=base_reward)
        d["composition"] = composition

    env, step = _start(_pack(tmp_path, drive=drive))
    result = _act(env, step, "WAIT")
    assert result.rewards.tolist() == pytest.approx([expected], rel=1e-6)
    # The authored terms are reported as authored; `composition` carries what the two steps changed,
    # so the components always sum to the delivered reward.
    components = result.info["reward_components"]
    assert components["extrinsic"].tolist() == [base_reward]
    assert components["composition"].tolist() == pytest.approx([expected - base_reward], rel=1e-6, abs=1e-7)
    summed = components["extrinsic"] + components["intrinsic"] + components["shaping"] + components["composition"]
    assert summed.tolist() == pytest.approx(result.rewards.tolist(), rel=1e-6)
    if not composition["normalize"] and composition["clip"] is None:
        assert components["composition"].tolist() == [0.0]


@pytest.mark.parametrize(
    "composition",
    [
        {"normalize": False, "clip": None, "log_components": True},
        {"normalize": False, "clip": None, "log_modifiers": True},
        {"normalize": False, "clip": {"min": 0.0, "maximum": 1.0}},
        {"normalize": False, "clip": {"min": 1.0, "max": 1.0}},
        {"normalize": False},
        {"normalize": False, "clip": {"min": float("nan"), "max": 1.0}},
        {"normalize": False, "clip": {"min": 0.0, "max": float("inf")}},
    ],
    ids=["log_components", "log_modifiers", "clip-unknown-key", "clip-empty-interval", "clip-omitted", "clip-nan", "clip-inf"],
)
def test_composition_refuses_what_it_does_not_implement(tmp_path: Path, composition: dict[str, Any]) -> None:
    assert "composition" in _refusal(_pack(tmp_path, drive=lambda d: d.update(composition=composition)))


def test_extrinsic_vfs_variable_pays_the_variable(tmp_path: Path) -> None:
    """`type: vfs_variable` with `variable: level` pays the variable's value, 0.75, every tick."""

    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d)
        d["extrinsic"] = {"type": "vfs_variable", "variable": "level", "apply_modifiers": []}

    pack = _pack(tmp_path, drive=drive, variables=lambda v: v["declarations"].append(_engine_scalar("level", 0.75)))
    env, step = _start(pack, worlds=2)
    assert _act(env, step, "WAIT").rewards.tolist() == [0.75, 0.75]


def test_extrinsic_vfs_variable_refuses_an_undeclared_variable(tmp_path: Path) -> None:
    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d)
        d["extrinsic"] = {"type": "vfs_variable", "variable": "levle", "apply_modifiers": []}

    pack = _pack(tmp_path, drive=drive, variables=lambda v: v["declarations"].append(_engine_scalar("level", 0.75)))
    message = _refusal(pack)
    assert "DAC-REF-016" in message
    assert "undefined VFS variable: levle" in message


@pytest.mark.parametrize(
    "extrinsic",
    [
        # `base_reward` belongs to constant_base_with_shaped_bonus; additive_unweighted reads `base`.
        {"type": "additive_unweighted", "base_reward": 1.0, "bars": ["energy"], "apply_modifiers": []},
        {"type": "additive_unweighted", "bars": ["energy"], "apply_modifiers": []},
        {"type": "multiplicative", "base": 1.0, "bars": ["energy"], "variable": "level", "apply_modifiers": []},
        {"type": "weighted_sum", "base": 0.0, "bar_bonuses": [{"bar": "energy", "center": 0.0, "scale": 1.0}], "apply_modifiers": []},
        {"type": "vfs_variable", "variable": "level", "variable_bonuses": [], "apply_modifiers": []},
        {"type": "hybrid", "base": 0.0, "bar_bonuses": [], "apply_modifiers": []},
    ],
    ids=["other-strategy-base", "base-omitted", "stray-variable", "ignored-center", "stray-bonuses", "hybrid"],
)
def test_extrinsic_strategy_refuses_fields_it_does_not_read(tmp_path: Path, extrinsic: dict[str, Any]) -> None:
    pack = _pack(
        tmp_path,
        drive=lambda d: d.update(extrinsic=extrinsic),
        variables=lambda v: v["declarations"].append(_engine_scalar("level", 0.75)),
    )
    assert "extrinsic" in _refusal(pack)


def test_polynomial_and_negative_weighted_sum_compile_and_pay_their_formula(tmp_path: Path) -> None:
    """The two documented forms the flat schema refused: a quadratic term and a negative weight."""

    def energy_fraction(env) -> float:
        index = env.meter_name_to_index["energy"]
        fraction = (env.meters - env.meter_bounds_min) / (env.meter_bounds_max - env.meter_bounds_min)
        return float(fraction[0, index])

    def polynomial(d: dict[str, Any]) -> None:
        _constant_drive(d)
        d["extrinsic"] = {
            "type": "polynomial",
            "base": 0.25,
            "bar_bonuses": [{"bar": "energy", "center": 2.0, "scale": 3.0}],
            "apply_modifiers": [],
        }

    env, step = _start(_pack(tmp_path / "polynomial", drive=polynomial))
    reward = _act(env, step, "WAIT").rewards.item()
    assert 0.0 < energy_fraction(env) < 1.0
    assert reward == pytest.approx(0.25 + 3.0 * energy_fraction(env) ** 2, rel=1e-6)

    def weighted(d: dict[str, Any]) -> None:
        _constant_drive(d)
        d["extrinsic"] = {
            "type": "weighted_sum",
            "base": 1.0,
            "bar_bonuses": [{"bar": "energy", "scale": -2.0}],
            "apply_modifiers": [],
        }

    env, step = _start(_pack(tmp_path / "weighted", drive=weighted))
    reward = _act(env, step, "WAIT").rewards.item()
    assert reward == pytest.approx(1.0 - 2.0 * energy_fraction(env), rel=1e-6)


@pytest.mark.parametrize(
    "block",
    [
        {"adaptive_config": {"enabled": True, "threshold": 100.0, "decay_rate": 0.995, "min_weight": 0.01}},
        {"adaptive_config": {"treshold": 100.0}},
        {"rnd_config": {"feature_dimm": 8}},
        {"count_config": {"quantisation_width": 0.5}},
        {"icm_config": {"hidden": 8}},
    ],
    ids=["enabled", "adaptive-typo", "rnd-typo", "count-typo", "icm-typo"],
)
def test_intrinsic_provider_blocks_refuse_unknown_keys(tmp_path: Path, block: dict[str, Any]) -> None:
    assert "intrinsic" in _refusal(_pack(tmp_path, drive=lambda d: d["intrinsic"].update(block)))


@pytest.mark.parametrize(
    "extrinsic",
    [
        {"type": "multiplicative", "base": float("nan"), "bars": ["energy"], "apply_modifiers": []},
        {"type": "weighted_sum", "base": 0.0, "bar_bonuses": [{"bar": "energy", "scale": float("inf")}], "apply_modifiers": []},
        {
            "type": "polynomial",
            "base": 0.0,
            "bar_bonuses": [{"bar": "energy", "center": float("inf"), "scale": 1.0}],
            "apply_modifiers": [],
        },
        {
            "type": "constant_base_with_shaped_bonus",
            "base_reward": float("-inf"),
            "bar_bonuses": [],
            "variable_bonuses": [],
            "apply_modifiers": [],
        },
    ],
    ids=["base-nan", "scale-inf", "exponent-inf", "base-reward-neg-inf"],
)
def test_non_finite_drive_number_is_refused(tmp_path: Path, extrinsic: dict[str, Any]) -> None:
    assert "finite" in _refusal(_pack(tmp_path, drive=lambda d: d.update(extrinsic=extrinsic)))


def test_non_finite_shaping_weight_is_refused(tmp_path: Path) -> None:
    def drive(d: dict[str, Any]) -> None:
        d["shaping"] = [{"type": "vfs_variable", "variable": "x", "weight": float("nan")}]

    assert "finite" in _refusal(_pack(tmp_path, drive=drive))


def test_shipped_pack_pays_its_vfs_variable_extrinsic() -> None:
    """`configs/test/drive_vfs_variable` declares a = 10, b = a + 5, c = b * 2 and rewards c."""
    pack = SOURCE_PACK.parent / "drive_vfs_variable"
    universe = UniverseCompiler().compile(pack, primary_level="L0_deps", use_cache=False)
    env, step = start_vector_action_episode(universe, level="L0_deps", worlds=("w0", "w1"))
    # The level enables no custom action; take each world's first legal one.
    result = step(env._build_action_masks().int().argmax(dim=1))
    assert result.info["reward_components"]["extrinsic"].tolist() == [30.0, 30.0]


CONFIGS = SOURCE_PACK.parents[1]


def _edited_drive(tmp_path: Path, source: Path, level: str, edit: Edit) -> str:
    """Compile a copy of a shipped pack with one drive edit and return the refusal."""
    pack = tmp_path / "pack"
    shutil.copytree(source, pack, ignore=shutil.ignore_patterns(".compiled"))
    path = editable_level_document_path(pack / "levels" / level, "drive.yaml")
    document = yaml.safe_load(path.read_text())
    edit(document["drive"])
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    with pytest.raises(CompilationError) as refusal:
        UniverseCompiler().compile(pack, primary_level=level, use_cache=False)
    return str(refusal.value)


@pytest.mark.parametrize(
    ("spelling", "hint"),
    [
        ("bar.energy", "'energy' is a meter"),
        ("global.level", "write 'level'"),
        ("nonesuch", "takes a registry variable's bare id (declared: "),
    ],
    ids=["meter", "qualified", "unknown"],
)
def test_misspelt_extrinsic_variable_refusal_names_the_spelling_to_use(tmp_path: Path, spelling: str, hint: str) -> None:
    def drive(d: dict[str, Any]) -> None:
        d["extrinsic"] = {"type": "vfs_variable", "variable": spelling, "apply_modifiers": []}

    pack = _pack(tmp_path, drive=drive, variables=lambda v: v["declarations"].append(_engine_scalar("level", 1.0)))
    message = _refusal(pack)
    assert "DAC-REF-016" in message
    assert hint in message


def test_timing_bonus_hour_past_the_levels_day_is_refused(tmp_path: Path) -> None:
    """L3_temporal_mechanics resolves a 24-tick day: hour 24 never comes, hour 23 does."""

    def drive(d: dict[str, Any]) -> None:
        d["shaping"] = [
            {
                "type": "timing_bonus",
                "weight": 1.0,
                "time_ranges": [{"start_hour": 23, "end_hour": 24, "affordance": "SLEEP", "multiplier": 2.0}],
            }
        ]

    message = _edited_drive(tmp_path, CONFIGS / "default_curriculum", "L3_temporal_mechanics", drive)
    assert "DAC-REF-019" in message
    assert "end_hour: 24" in message and "24 ticks long" in message
    assert "start_hour: 23" not in message


def test_diversity_bonus_above_the_deployed_roster_is_refused(tmp_path: Path) -> None:
    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d)
        d["shaping"] = [{"type": "diversity_bonus", "weight": 1.0, "min_unique_affordances": 99}]

    message = _refusal(_pack(tmp_path, drive=drive))
    assert "DAC-REF-020" in message
    assert "needs 99 unique affordances" in message


def test_approach_reward_on_an_aspatial_substrate_is_refused(tmp_path: Path) -> None:
    training = yaml.safe_load((CONFIGS / "aspatial_test" / "levels" / "L0" / "curriculum.yaml").read_text())
    target = training["curriculum"]["enabled_affordances"][0]

    def drive(d: dict[str, Any]) -> None:
        d["shaping"] = [{"type": "approach_reward", "weight": 1.0, "target_affordance": target, "max_distance": 4.0}]

    message = _edited_drive(tmp_path, CONFIGS / "aspatial_test", "L0", drive)
    assert "DAC-REF-021" in message
    assert "substrate is aspatial" in message


@pytest.mark.parametrize(
    ("base", "composition", "removed_per_step", "large_modifier"),
    [
        (5.0, {"normalize": False, "clip": {"min": -1.0, "max": 2.0}}, 2.0 - 5.0, False),
        (5.0, {"normalize": True, "clip": None}, 0.9999092 - 5.0, False),  # tanh(5)
        (100.0, {"normalize": False, "clip": {"min": -1.0, "max": 0.1}}, 0.1 - 100.0, False),
        (2**24, {"normalize": True, "clip": {"min": -0.125, "max": 0.125}}, 0.125 - 2**48, True),
        (2**24, {"normalize": True, "clip": {"min": -0.13, "max": 0.13}}, 0.13 - 2**48, True),
    ],
    ids=["clip", "normalize", "large-cancellation", "five-steps-at-arithmetic-cap", "round-once-at-publication"],
)
def test_a_composed_run_completes_and_every_sink_sums_to_the_delivered_total(
    tmp_path: Path, base: float, composition: dict[str, Any], removed_per_step: float, large_modifier: bool
) -> None:
    """A real run under a binding composition: the residual is its own component in the database and the recording."""
    import sqlite3
    from contextlib import closing

    import lz4.frame
    import msgpack
    from tensorboard.compat.proto.types_pb2 import DT_DOUBLE

    from tests.test_townlet.regressions.test_episode_lane_sinks import chart_value, events_for
    from townlet.config.world_roster import WorldRosterDeclaration
    from townlet.demo.database import DemoDatabase
    from townlet.demo.runner import DemoRunner

    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d, base_reward=base)
        d["composition"] = composition
        if large_modifier:
            d["modifiers"] = {"test": {"bar": "energy", "ranges": [{"name": "all", "min": 0.0, "max": 1.0, "multiplier": 2**24}]}}
            d["extrinsic"]["apply_modifiers"] = ["test"]

    pack = _pack(tmp_path, drive=drive)
    steps = 5 if large_modifier else 3
    level_dir = pack / "levels" / LEVEL
    document = read_level_documents(level_dir)
    document["run"]["identity"]["worlds"] = 1
    document["curriculum"]["episode"]["time_limit"] = steps
    document["run"]["envelope"]["recording"] = {
        "enabled": True,
        "output_dir": "recordings",
        "max_queue_size": 100,
        "compression": "lz4",
        "criteria": {"periodic": {"enabled": True, "interval": 1}},
    }
    write_level_documents(level_dir, document)
    learner_path = level_dir / "learner.yaml"
    learner = yaml.safe_load(learner_path.read_text())
    learner["learner"]["loss"] = {"type": "huber", "huber_delta": 1.0}
    learner_path.write_text(yaml.safe_dump(learner, sort_keys=False))

    db_path = tmp_path / "demo.db"
    with DemoRunner(
        config_dir=pack,
        db_path=db_path,
        checkpoint_dir=tmp_path / "checkpoints",
        world_roster=WorldRosterDeclaration(("composed-world",)),
        max_episodes=1,
        level_name=LEVEL,
    ) as runner:
        runner.run()
    assert runner.current_episode == 1

    parts = ("extrinsic_reward", "intrinsic_reward", "shaping_reward", "composition_reward")
    with closing(sqlite3.connect(db_path)) as connection:
        connection.row_factory = sqlite3.Row
        (episode,) = [dict(row) for row in connection.execute("SELECT * FROM episodes")]
    with DemoDatabase(db_path) as reopened:
        (recording,) = reopened.list_scoped_recordings(run_id=runner.training_run.run_id, lane=0)
    for row in (episode, recording):
        assert row["composition_reward"] == pytest.approx(removed_per_step * steps, rel=1e-5)
        if not large_modifier:
            assert row["total_reward"] == pytest.approx(sum(row[part] for part in parts), rel=1e-5, abs=1e-6)
        assert row["total_reward"] != pytest.approx(row["extrinsic_reward"])

    decoded = msgpack.unpackb(lz4.frame.decompress((runner.recordings_root / recording["file_path"]).read_bytes()), raw=False)
    assert len(decoded["steps"]) == steps
    for frame in decoded["steps"]:
        assert frame["composition_reward"] == pytest.approx(removed_per_step, rel=1e-5)
        if not large_modifier:
            assert frame["reward"] == pytest.approx(sum(frame[part] for part in parts), rel=1e-5, abs=1e-6)
    metadata = decoded["metadata"]
    assert metadata["composition_reward"] == pytest.approx(removed_per_step * steps, rel=1e-5)
    if large_modifier:
        from townlet.environment.reward_ledger import reconcile

        delivered = steps * torch.tensor(composition["clip"]["max"]).item()
        episode_residual = delivered - steps * 2**48
        if composition["clip"]["max"] == 0.13:
            assert math.fsum(frame["composition_reward"] for frame in decoded["steps"]) != episode_residual
        chart = events_for(runner)
        chart_row = {
            f"{name.lower()}_reward": chart_value(chart, f"agent_0/Episode/{name}_Reward", episode=0, dtype=DT_DOUBLE)
            for name in ("Total", "Extrinsic", "Intrinsic", "Shaping", "Composition")
        }
        for row in (episode, recording, metadata, chart_row):
            assert row["total_reward"] == delivered
            assert row["extrinsic_reward"] == steps * 2**48
            assert row["composition_reward"] == episode_residual
            reconcile(row["total_reward"], *(row[part] for part in parts))
    else:
        assert metadata["total_reward"] == pytest.approx(sum(metadata[part] for part in parts), rel=1e-5, abs=1e-6)


@pytest.mark.parametrize(
    ("recurrent", "prioritized", "previous_version"),
    [(False, False, 6), (False, True, 7), (True, False, 9), (True, True, 11)],
    ids=["flat", "flat-per", "recurrent", "recurrent-per"],
)
def test_replay_checkpoint_stores_only_the_delivered_reward_after_clipping(
    tmp_path: Path, recurrent: bool, prioritized: bool, previous_version: int
) -> None:
    from tests.test_townlet.integration.test_recurrent_bptt_runtime import RECURRENT_SLOTS
    from townlet.config.world_roster import WorldRosterDeclaration
    from townlet.demo.runner import DemoRunner
    from townlet.training.replay_contract import FlatReplayRequest, PrioritizedReplayPolicy, SequentialReplayRequest, UniformReplayPolicy

    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d, base_reward=5.0)
        d["composition"] = {"normalize": False, "clip": {"min": -1.0, "max": 2.0}}

    pack = _pack(tmp_path, drive=drive)
    level_dir = pack / "levels" / LEVEL
    config = read_level_documents(level_dir)
    config["run"]["identity"]["worlds"] = 1
    config["curriculum"]["episode"]["time_limit"] = 1
    write_level_documents(level_dir, config)
    brain_path = pack / "brain.yaml"
    brain = yaml.safe_load(brain_path.read_text())["brain"]
    if recurrent:
        brain.update(RECURRENT_SLOTS)
        author_recurrent_pack(pack, length=1, sequence_mode="fixed_full", retention_mode="whole_episode", objective="window_mean")
    if prioritized:
        prioritize_level(level_dir / "learner.yaml", alpha=0.6, beta=0.4, annealing=False, sampling_mode="successive_without_replacement")
    brain_path.write_text(yaml.safe_dump({"brain": brain}))
    with DemoRunner(
        config_dir=pack,
        db_path=tmp_path / "metrics.db",
        checkpoint_dir=tmp_path / "checkpoints",
        world_roster=WorldRosterDeclaration(("clipped-world",)),
        level_name=LEVEL,
        max_episodes=1,
    ) as runner:
        runner.run()
        replay = runner.population.replay_buffer
        payload = replay.serialize()
        if recurrent:
            options = replay.replay_options
            request = SequentialReplayRequest(1, 1, 1, options)
        else:
            policy = (
                PrioritizedReplayPolicy(type="prioritized", sampling_mode="successive_without_replacement")
                if prioritized
                else UniformReplayPolicy(type="uniform")
            )
            request = FlatReplayRequest(1, 1, policy)
        sampled = replay.sample_batch(request, lineage=None)
        rows = payload["episodes"][0] if recurrent else payload
        assert rows["rewards"][0].item() == sampled.rewards.item() == 2.0
        assert not any(key.startswith("rewards_") for key in rows)
        assert not hasattr(sampled, "rewards_extrinsic")
        with pytest.raises(ValueError, match="format_version"):
            replay.load_from_serialized({**payload, "format_version": previous_version}, lineage=None)


def test_interrupted_run_publishes_the_clipped_prefix_without_a_native_outcome(tmp_path: Path, monkeypatch) -> None:
    from townlet.config.world_roster import WorldRosterDeclaration
    from townlet.demo.database import DemoDatabase
    from townlet.demo.runner import DemoRunner
    from townlet.population.vectorized import VectorizedPopulation

    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d, base_reward=5.0)
        d["composition"] = {"normalize": False, "clip": {"min": -1.0, "max": 0.1}}

    pack = _pack(tmp_path, drive=drive)
    level_dir = pack / "levels" / LEVEL
    # This test needs a live prefix even after the meters are depleted.
    bars_path = level_dir / "bars.yaml"
    bars = yaml.safe_load(bars_path.read_text())
    for meter in bars["bars"]["meters"]:
        meter["bounds"].update(lethal_min=False, lethal_max=False)
    bars_path.write_text(yaml.safe_dump(bars, sort_keys=False))
    config = read_level_documents(level_dir)
    config["run"]["identity"]["worlds"] = 1
    config["curriculum"]["episode"]["time_limit"] = 101
    write_level_documents(level_dir, config)
    steps = 0
    real_step = VectorizedPopulation.step_population
    interruption = KeyboardInterrupt("stop before lane finalization")

    def step(population, env):
        nonlocal steps
        if steps == 100:
            assert not population.episode_completed.any()
            raise interruption
        result = real_step(population, env)
        assert result.rewards[0].item() == torch.tensor(0.1).item()
        steps += 1
        return result

    monkeypatch.setattr(VectorizedPopulation, "step_population", step)
    db = tmp_path / "metrics.db"
    with (
        DemoRunner(
            config_dir=pack,
            db_path=db,
            checkpoint_dir=tmp_path / "checkpoints",
            world_roster=WorldRosterDeclaration(("interrupted-world",)),
            level_name=LEVEL,
            max_episodes=1,
        ) as runner,
        pytest.raises(KeyboardInterrupt) as caught,
    ):
        runner.run()
    assert caught.value is interruption
    assert caught.value.__cause__ is None
    with DemoDatabase(db) as reopened:
        (episode,) = reopened.get_latest_episodes()
    assert episode["completion_reason"] == "shutdown"
    assert episode["survival_time"] == 100
    assert episode["total_reward"] == 100 * torch.tensor(0.1).item()
    assert episode["total_reward"] == pytest.approx(
        sum(episode[f"{name}_reward"] for name in ("extrinsic", "intrinsic", "shaping", "composition")), abs=1e-12
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("base_reward", 2**60),
        ("clip.max", 2**24 + 1),
        ("clip.min", -(2**24 + 1)),
        ("shaping.weight", 2**24 + 1),
        ("modifier.multiplier", -(2**24 + 1)),
    ],
)
def test_drive_compilation_bounds_authored_reward_arithmetic(tmp_path: Path, field: str, value: float) -> None:
    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d)
        d["composition"] = {"normalize": True, "clip": None}
        if field == "base_reward":
            d["extrinsic"]["base_reward"] = value
        elif field.startswith("clip."):
            d["composition"]["clip"] = {"min": -1.0, "max": 1.0} | {field.split(".")[1]: value}
        elif field == "shaping.weight":
            d["shaping"] = [{"type": "efficiency_bonus", "weight": value, "bar": "energy", "threshold": 0.5}]
        else:
            d["modifiers"] = {"test": {"bar": "energy", "ranges": [{"name": "all", "min": 0.0, "max": 1.0, "multiplier": value}]}}
            d["extrinsic"]["apply_modifiers"] = ["test"]

    message = _refusal(_pack(tmp_path, drive=drive))
    assert field.rsplit(".", 1)[-1] in message
    assert "16,777,216" in message
    assert "limit float32 overflow risk" in message


def test_drive_compilation_accepts_exact_reward_constant_bound(tmp_path: Path) -> None:
    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d, base_reward=2**24)
        d["composition"] = {"normalize": True, "clip": None}

    env, step = _start(_pack(tmp_path, drive=drive))
    result = _act(env, step, "WAIT")
    assert result.rewards.tolist() == [1.0]
    assert result.info["reward_components"]["composition"].tolist() == [1 - 2**24]


def test_cancelling_vfs_rewards_with_first_visit_curiosity_publish(tmp_path: Path, monkeypatch) -> None:
    import lz4.frame
    import msgpack

    from townlet.config.world_roster import WorldRosterDeclaration
    from townlet.demo.database import DemoDatabase
    from townlet.demo.runner import DemoRunner
    from townlet.environment.dac_engine import DACEngine

    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d)
        d["extrinsic"] = {"type": "vfs_variable", "variable": "large_signal", "apply_modifiers": []}
        d["intrinsic"] = {
            "strategy": "count_based",
            "base_weight": 1.0,
            "initial_weight": 1.0,
            "scope": "shared",
            "apply_modifiers": [],
            "count_config": {"quantization_width": 0.5, "max_entries": 100_000},
        }
        d["shaping"] = [{"type": "vfs_variable", "variable": "large_signal", "weight": -1.0}]
        d["composition"] = {"normalize": False, "clip": None}

    pack = _pack(tmp_path, drive=drive, variables=lambda v: v["declarations"].append(_engine_scalar("large_signal", float(2**60))))
    level_dir = pack / "levels" / LEVEL
    document = read_level_documents(level_dir)
    document["run"]["identity"]["worlds"] = 1
    document["curriculum"]["episode"]["time_limit"] = 1
    document["run"]["envelope"]["recording"] = {
        "enabled": True,
        "output_dir": "recordings",
        "max_queue_size": 100,
        "compression": "lz4",
        "criteria": {"periodic": {"enabled": True, "interval": 1}},
    }
    write_level_documents(level_dir, document)
    db_path = tmp_path / "demo.db"
    calculate = DACEngine.calculate_rewards

    def assert_device_composition(self, *args, **kwargs):
        result = calculate(self, *args, **kwargs)
        delivered, _, components = result
        residual = components["composition"]
        assert residual.device == delivered.device and residual.dtype == torch.float64
        assert residual.tolist() == [0.0]  # The small intrinsic term is lost in the device sum.
        return result

    monkeypatch.setattr(DACEngine, "calculate_rewards", assert_device_composition)
    with DemoRunner(
        config_dir=pack,
        db_path=db_path,
        checkpoint_dir=tmp_path / "checkpoints",
        world_roster=WorldRosterDeclaration(("cancelling-world",)),
        level_name=LEVEL,
        max_episodes=1,
    ) as runner:
        runner.run()
    with DemoDatabase(db_path) as database:
        (row,) = database.get_latest_episodes()
        (recording,) = database.list_scoped_recordings(run_id=runner.training_run.run_id, lane=0)
    frame = msgpack.unpackb(lz4.frame.decompress((runner.recordings_root / recording["file_path"]).read_bytes()), raw=False)["steps"][0]
    assert frame["composition_reward"] == -1.0  # The stored frame uses the exact scalar ledger.
    assert [row[f"{name}_reward"] for name in ("total", "extrinsic", "intrinsic", "shaping", "composition")] == [
        0.0,
        2**60,
        1.0,
        -(2**60),
        -1.0,
    ]


def test_dac_rejects_nonfinite_component_even_when_clipped(tmp_path: Path) -> None:
    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d)
        d["extrinsic"] = {"type": "vfs_variable", "variable": "large_signal", "apply_modifiers": ["test"]}
        d["modifiers"] = {"test": {"bar": "energy", "ranges": [{"name": "all", "min": 0.0, "max": 1.0, "multiplier": 2**24}]}}
        d["composition"] = {"normalize": True, "clip": {"min": -0.125, "max": 0.125}}

    pack = _pack(tmp_path, drive=drive, variables=lambda v: v["declarations"].append(_engine_scalar("large_signal", float(2**126))))
    env, step = _start(pack)
    with pytest.raises(ValueError, match=r"L0_test.*vfs_variable.*lane 0.*non-finite.*extrinsic=inf"):
        _act(env, step, "WAIT")


@pytest.fixture
def recorded_vfs_runner(tmp_path: Path):
    """Supply a known VFS input trace while running the real DAC, learner and sinks."""
    from townlet.config.world_roster import WorldRosterDeclaration
    from townlet.demo.runner import DemoRunner

    def build(values: list[float], *, clip: bool, rnd: bool = False) -> DemoRunner:
        def drive(d: dict[str, Any]) -> None:
            _constant_drive(d)
            if rnd:
                d["intrinsic"] = {
                    "strategy": "rnd",
                    "base_weight": 1.0,
                    "initial_weight": 1.0,
                    "scope": "shared",
                    "apply_modifiers": [],
                    "rnd_config": {"feature_dim": 128, "learning_rate": 0.0001, "predictor_batch_size": 32},
                }
            d["extrinsic"] = {"type": "vfs_variable", "variable": "signal", "apply_modifiers": ["test"] if clip else []}
            if clip:
                d["modifiers"] = {"test": {"bar": "energy", "ranges": [{"name": "all", "min": 0.0, "max": 1.0, "multiplier": 2**24}]}}
            d["composition"] = {"normalize": False, "clip": {"min": -0.125, "max": 0.125} if clip else None}

        pack = _pack(tmp_path, drive=drive, variables=lambda v: v["declarations"].append(_engine_scalar("signal", 0.0)))
        level_dir = pack / "levels" / LEVEL
        config = read_level_documents(level_dir)
        config["run"]["identity"]["worlds"] = 1
        config["curriculum"]["episode"]["time_limit"] = len(values)
        config["run"]["envelope"]["recording"] = {
            "enabled": True,
            "output_dir": "recordings",
            "max_queue_size": 100,
            "compression": "lz4",
            "criteria": {"periodic": {"enabled": True, "interval": 1}},
        }
        write_level_documents(level_dir, config)

        rules = [
            {
                "id": f"reward_input_{tick}",
                "phase": "apply_transition_rules",
                "condition": f"tick == {tick}",
                "writes": [
                    {
                        "variable_id": "signal",
                        "expression": repr(value),
                        "composition": "overwrite",
                        "condition": None,
                        "clamp": None,
                        "effect": None,
                    }
                ],
            }
            for tick, value in enumerate(values)
        ]
        (pack / "transition_rules.yaml").write_text(yaml.safe_dump({"transition_rules": {"version": "1.0", "transition_rules": rules}}))
        return DemoRunner(
            config_dir=pack,
            db_path=tmp_path / "demo.db",
            checkpoint_dir=tmp_path / "checkpoints",
            world_roster=WorldRosterDeclaration(("reward-world",)),
            max_episodes=1,
            level_name=LEVEL,
        )

    return build


def test_reward_cancellation_keeps_replay_and_all_episode_sinks_exactly_equal(recorded_vfs_runner) -> None:
    import lz4.frame
    import msgpack
    from tensorboard.compat.proto.types_pb2 import DT_DOUBLE

    from tests.test_townlet.regressions.test_episode_lane_sinks import chart_value, events_for
    from townlet.demo.database import DemoDatabase
    from townlet.recording.replay import inclusive_recording_reward_prefix

    values = [float(2**60), 1.0, float(-(2**60))]
    with recorded_vfs_runner(values, clip=False) as runner:
        runner.run()

    with DemoDatabase(runner.db_path) as database:
        (episode,) = database.get_latest_episodes()
        (recording,) = database.list_scoped_recordings(run_id=runner.training_run.run_id, lane=0)
    decoded = msgpack.unpackb(lz4.frame.decompress((runner.recordings_root / recording["file_path"]).read_bytes()), raw=False)
    steps = decoded["steps"]
    assert [step["reward"] for step in steps] == values
    assert [inclusive_recording_reward_prefix(steps, index) for index in range(3)] == [values[0], values[0], 1.0]
    assert episode["total_reward"] == recording["total_reward"] == decoded["metadata"]["total_reward"] == 1.0
    assert episode["extrinsic_reward"] == recording["extrinsic_reward"] == decoded["metadata"]["extrinsic_reward"] == 1.0
    (lane,) = runner.population.completed_outcomes
    assert lane.reward_total == lane.reward_extrinsic == 1.0
    chart = events_for(runner)
    assert chart_value(chart, "agent_0/Episode/Total_Reward", episode=0, dtype=DT_DOUBLE) == 1.0
    assert chart_value(chart, "agent_0/Episode/Extrinsic_Reward", episode=0, dtype=DT_DOUBLE) == 1.0


@pytest.mark.parametrize("source", ["dac", "rnd", "provider-return"])
def test_nonfinite_reward_fails_run_without_committing_open_episode(recorded_vfs_runner, monkeypatch, source) -> None:
    from tests.test_townlet.regressions.test_episode_lane_sinks import events_for
    from townlet.demo.database import DemoDatabase
    from townlet.environment.reward_ledger import NonFiniteRewardError
    from townlet.exploration.rnd import RNDExploration
    from townlet.training.load_modes import select_latest_checkpoint

    reward_calls = 0
    if source != "dac":
        compute = RNDExploration.compute_intrinsic_rewards

        def poison_tick_two(self, observations, *, update_stats):
            nonlocal reward_calls
            reward_calls += 1
            if reward_calls == 2:
                if source == "provider-return":
                    return observations.new_full((len(observations),), float("inf"))
                with monkeypatch.context() as patch:
                    patch.setattr(self.predictor_network, "forward", lambda obs: torch.full_like(self.fixed_network(obs), float("inf")))
                    return compute(self, observations, update_stats=update_stats)
            return compute(self, observations, update_stats=update_stats)

        monkeypatch.setattr(RNDExploration, "compute_intrinsic_rewards", poison_tick_two)
    expected = {
        "dac": r"L0_test.*vfs_variable.*lane 0.*non-finite.*extrinsic=inf",
        "rnd": "RND produced nonfinite novelty",
        "provider-return": "provider returned nonfinite novelty",
    }
    with recorded_vfs_runner([1.0, float(2**126), 1.0], clip=True, rnd=source != "dac") as runner:
        with pytest.raises(NonFiniteRewardError, match=expected[source]):
            runner.run()
    if source != "dac":
        assert reward_calls == 2

    assert runner.current_episode == 0
    with DemoDatabase(runner.db_path) as database:
        assert database.get_system_state("training_status") == "failed"
        assert database.get_latest_episodes() == []
        assert database.get_owned_batch(0) is None
        assert database.list_scoped_recordings(run_id=runner.training_run.run_id, lane=0) == []
    assert runner.recorder is not None
    assert not list(runner.recorder.output_dir.rglob("*.lz4"))
    assert runner.population.runtime_registry.get_owned_batch(0) is None
    assert runner.episode_termination == ()
    assert select_latest_checkpoint(runner.checkpoint_dir, run_id=runner.training_run.run_id) is None
    tags = events_for(runner).Tags()
    assert not tags["scalars"]
    assert not any(tag.startswith("Owned/Batch") or "/Episode/" in tag or "/Rewards/" in tag for tag in tags["tensors"])


@pytest.mark.asyncio
@pytest.mark.parametrize("consumer", ["viewer", "evaluation"])
async def test_served_reward_cancellation_keeps_the_small_contribution(tmp_path: Path, recorded_vfs_runner, consumer: str) -> None:
    from townlet.config.world_roster import WorldRosterDeclaration
    from townlet.demo.live_inference import LiveInferenceServer
    from townlet.demo.policy_evaluation import _run_episode

    values = [float(2**60), 1.0, float(-(2**60))]
    with recorded_vfs_runner(values, clip=False):
        pass
    server = LiveInferenceServer(
        source_run_id="reward-viewer",
        checkpoint_dir=tmp_path / "viewer-checkpoints",
        level_name=LEVEL,
        config_dir=tmp_path / "pack",
        world_roster=WorldRosterDeclaration(("reward-world",)),
        viewer_overrides={"episode_cap": 3, "reward_metric": "extrinsic"},
    )
    server.device = torch.device("cpu")
    try:
        await server.startup()
        if consumer == "viewer":
            server._begin_served_episode()
            (first,) = server._advance_served_episode()
            (second,) = server._advance_served_episode()
            update, end = server._advance_served_episode()
            assert [step["reward"] for step in (first, second, update)] == values
            assert [step["cumulative_total_reward"] for step in (first, second, update)] == [values[0], values[0], 1.0]
            assert end["total_reward"] == end["extrinsic_reward"] == end["reward_metric_total"] == 1.0
        else:
            (record,) = _run_episode(server)
            assert record["total_reward"] == record["reward_components"]["extrinsic"] == record["metric_reward"] == 1.0
    finally:
        await server.shutdown()
