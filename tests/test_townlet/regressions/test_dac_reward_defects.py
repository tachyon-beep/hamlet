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
from tests.test_townlet.helpers.config_builder import (
    append_rules,
    drop_lethal_terminals,
    pay_unpaid_terminals,
    read_level_documents,
    write_level_documents,
)
from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from tests.test_townlet.regressions.fixtures.replay_config import author_recurrent_pack, prioritize_level
from tests.test_townlet.utils.demo_db import latest_episodes, owned_batch
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

LEVEL = "L0_test"
SOURCE_PACK = Path(__file__).resolve().parents[3] / "configs" / "test" / "model_config"

Edit = Callable[[dict[str, Any]], None]


def _term(term_id: str, value: str, when: str = "true") -> dict[str, str]:
    return {"id": term_id, "kind": "step", "eligibility": "continuing", "weight": "1.0", "when": when, "value": value}


def _constant_drive(drive: dict[str, Any], base_reward: float = 1.0) -> None:
    """Reduce the drive to a constant extrinsic reward: no meter terms, curiosity or shaping."""
    drive["extrinsic"] = [_term("alive", repr(float(base_reward)))]
    drive["shaping"] = []


def _count_curiosity() -> dict[str, Any]:
    return {
        "strategy": "count_based",
        "base_weight": 1.0,
        "weight": "1.0",
        "initial_weight": 1.0,
        "scope": "shared",
        "count_config": {"quantization_width": 0.5, "max_entries": 100_000},
    }


def _pack(
    tmp_path: Path,
    *,
    drive: Edit | None = None,
    intrinsic: dict[str, Any] | None = None,
    variables: Edit | None = None,
    settings: Edit | None = None,
) -> Path:
    pack = tmp_path / "pack"
    shutil.copytree(SOURCE_PACK, pack, ignore=shutil.ignore_patterns(".compiled"))
    learner_path = pack / "levels" / LEVEL / "learner.yaml"
    learner = yaml.safe_load(learner_path.read_text())
    learner["learner"]["intrinsic"] = {"strategy": "none"} if intrinsic is None else intrinsic
    learner_path.write_text(yaml.safe_dump(learner, sort_keys=False))
    for path, key, edit in (
        (pack / "levels" / LEVEL / "drive.yaml", "drive", drive),
        (pack / "groups.yaml", "groups", variables),
        (pack / "levels" / LEVEL / "level.yaml", "level", settings),
    ):
        if edit is not None:
            document = yaml.safe_load(path.read_text())
            if key == "groups":
                edit({"declarations": agent_members(document)})
            else:
                edit(document[key])
            if key == "drive":
                pay_unpaid_terminals(document[key], pack / "levels" / LEVEL)
            path.write_text(yaml.safe_dump(document, sort_keys=False))
    return pack


def _start(pack: Path, worlds: int = 1):
    universe = UniverseCompiler().compile(pack, use_cache=False)
    return start_vector_action_episode(universe, level=LEVEL, worlds=tuple(f"w{i}" for i in range(worlds)))


def _act(env, step, name: str):
    return step(torch.full((env.num_agents,), env.action_ids[name], dtype=torch.long, device=env.device))


def _refusal(pack: Path) -> str:
    with pytest.raises(CompilationError) as refusal:
        UniverseCompiler().compile(pack, use_cache=False)
    return str(refusal.value)


def _engine_scalar(variable_id: str, initial_value: float) -> dict[str, Any]:
    return {
        "id": variable_id,
        "readable_by": ["engine"],
        "writable_by": ["engine"],
        "type": "scalar",
        "lifetime": "episode",
        "expression": None,
        "exposed_to": [],
        "bounds": None,
        "initial_value": initial_value,
        "description": "constant reward input",
    }


@pytest.mark.parametrize(("value", "expected"), [(-0.5, 2.0), (0.25, 2.0), (0.5, 7.0), (1.5, 7.0)])
def test_a_variable_scaled_term_pays_its_authored_branch(tmp_path: Path, value: float, expected: float) -> None:
    """`where(level >= 0.5, 7.0, 2.0)` on a base of 1.0: an authored branch has no range to fall outside of."""

    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d)
        d["extrinsic"] = [_term("alive", "1.0 * where(level >= 0.5, 7.0, 2.0)")]

    pack = _pack(tmp_path, drive=drive, variables=lambda v: v["declarations"].append(_engine_scalar("level", value)))
    env, step = _start(pack)
    assert _act(env, step, "WAIT").rewards.tolist() == [expected]


def _undeploy_sleep(pack: Path) -> Path:
    training_path = pack / "levels" / LEVEL / "level.yaml"
    training = yaml.safe_load(training_path.read_text())
    training["level"]["enabled_affordances"].remove("SLEEP")
    training_path.write_text(yaml.safe_dump(training, sort_keys=False))
    arena_path = training_path.with_name("arena.yaml")
    arena = yaml.safe_load(arena_path.read_text())
    del arena["arena"]["placement"]["affordances"]["SLEEP"]
    arena_path.write_text(yaml.safe_dump(arena, sort_keys=False))
    return pack


def test_approach_shaping_on_an_affordance_the_level_does_not_deploy_is_refused(tmp_path: Path) -> None:
    """SLEEP is in the pack vocabulary but not in this level's enabled_affordances: it has no distance to close."""
    bonus = _term("approach_sleep", 'clamp(1.0 * (1.0 - distance_to_affordance("SLEEP") / 4.0), 0.0, 1.0)')

    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d)
        d["shaping"] = [bonus]

    message = _refusal(_undeploy_sleep(_pack(tmp_path, drive=drive)))
    assert "EXPRESSION-AFFORDANCE-UNDEPLOYED" in message
    assert "does not deploy 'SLEEP'" in message
    assert "drive:shaping[0]" in message


def test_a_completion_bonus_on_an_affordance_the_level_does_not_deploy_never_pays(tmp_path: Path) -> None:
    """Nobody completes an affordance the level does not deploy, so `completed("SLEEP")` reads false there."""

    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d)
        d["shaping"] = [_term("completed_sleep", "1.0", when='completed("SLEEP")')]

    env, step = _start(_undeploy_sleep(_pack(tmp_path, drive=drive)))
    assert _act(env, step, "WAIT").rewards.tolist() == [1.0] * env.num_agents


def test_composition_component_is_zero_when_the_sum_is_exact(tmp_path: Path) -> None:
    """The delivered total is the sum of the terms; `composition` carries only its float32 rounding."""
    env, step = _start(_pack(tmp_path, drive=lambda d: _constant_drive(d, base_reward=5.0)))
    result = _act(env, step, "WAIT")
    assert result.rewards.tolist() == [5.0]
    components = result.info["reward_components"]
    assert components["extrinsic"].tolist() == [5.0]
    assert components["composition"].tolist() == [0.0]
    summed = components["extrinsic"] + components["intrinsic"] + components["shaping"] + components["composition"]
    assert summed.tolist() == result.rewards.tolist()


def test_extrinsic_vfs_variable_pays_the_variable(tmp_path: Path) -> None:
    """A term whose value is the variable `level` pays its value, 0.75, every tick."""

    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d)
        d["extrinsic"] = [_term("level", "level")]

    pack = _pack(tmp_path, drive=drive, variables=lambda v: v["declarations"].append(_engine_scalar("level", 0.75)))
    env, step = _start(pack, worlds=2)
    assert _act(env, step, "WAIT").rewards.tolist() == [0.75, 0.75]


def test_extrinsic_vfs_variable_refuses_an_undeclared_variable(tmp_path: Path) -> None:
    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d)
        d["extrinsic"] = [_term("level", "levle")]

    pack = _pack(tmp_path, drive=drive, variables=lambda v: v["declarations"].append(_engine_scalar("level", 0.75)))
    message = _refusal(pack)
    assert "'levle' names no variable" in message
    assert "drive:extrinsic[0].value" in message


@pytest.mark.parametrize(
    "extrinsic",
    [
        {"type": "multiplicative", "base": 1.0, "bars": ["energy"], "apply_modifiers": []},
        {"type": "vfs_variable", "variable": "level", "apply_modifiers": []},
        [{"type": "constant_base_with_shaped_bonus", "base_reward": 1.0}],
        [{"id": "alive", "kind": "step", "when": "true", "value": "1.0", "type": "multiplicative"}],
    ],
    ids=["strategy-mapping", "vfs-variable-mapping", "strategy-in-a-list", "stray-type"],
)
def test_an_old_shape_extrinsic_is_refused(tmp_path: Path, extrinsic: Any) -> None:
    pack = _pack(
        tmp_path,
        drive=lambda d: d.update(extrinsic=extrinsic),
        variables=lambda v: v["declarations"].append(_engine_scalar("level", 0.75)),
    )
    message = _refusal(pack)
    assert "extrinsic" in message
    assert f"levels/{LEVEL}/drive.yaml" in message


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
    original = yaml.safe_load((SOURCE_PACK / "levels" / LEVEL / "learner.yaml").read_text())
    assert "intrinsic" in _refusal(_pack(tmp_path, intrinsic={**original["learner"]["intrinsic"], **block}))


def test_non_finite_intrinsic_base_weight_is_refused(tmp_path: Path) -> None:
    assert "finite" in _refusal(_pack(tmp_path, intrinsic={**_count_curiosity(), "base_weight": float("nan")}))


def test_shipped_pack_pays_its_vfs_variable_extrinsic() -> None:
    """`configs/test/drive_vfs_variable` declares a = 10, b = a + 5, c = b * 2 and rewards c."""
    pack = SOURCE_PACK.parent / "drive_vfs_variable"
    universe = UniverseCompiler().compile(pack, use_cache=False)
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
    pay_unpaid_terminals(document["drive"], pack / "levels" / level)
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    with pytest.raises(CompilationError) as refusal:
        UniverseCompiler().compile(pack, use_cache=False)
    return str(refusal.value)


@pytest.mark.parametrize(
    ("spelling", "hint"),
    [
        ("bar.energy", "write 'energy'"),
        ("global.level", "'level'"),
        ("nonesuch", "'nonesuch' names no variable"),
    ],
    ids=["retired-meter-root", "qualified", "unknown"],
)
def test_misspelt_term_reference_names_the_spelling_to_use(tmp_path: Path, spelling: str, hint: str) -> None:
    def drive(d: dict[str, Any]) -> None:
        d["extrinsic"] = [_term("alive", f"1.0 * {spelling}")]

    pack = _pack(tmp_path, drive=drive, variables=lambda v: v["declarations"].append(_engine_scalar("level", 1.0)))
    message = _refusal(pack)
    assert hint in message
    assert "drive:extrinsic[0].value" in message


def test_approach_reward_on_an_aspatial_substrate_is_refused(tmp_path: Path) -> None:
    training = yaml.safe_load((CONFIGS / "aspatial_test" / "levels" / "L0" / "level.yaml").read_text())
    target = training["level"]["enabled_affordances"][0]

    def drive(d: dict[str, Any]) -> None:
        d["shaping"] = [_term("approach", f'clamp(1.0 * (1.0 - distance_to_affordance("{target}") / 4.0), 0.0, 1.0)')]

    message = _edited_drive(tmp_path, CONFIGS / "aspatial_test", "L0", drive)
    assert "EXPRESSION-POSITION-ASPATIAL" in message
    assert "drive:shaping[0].value" in message


def test_a_rounded_run_completes_and_every_sink_sums_to_the_delivered_total(tmp_path: Path) -> None:
    """A real run whose float32 delivery rounds the intrinsic term away: the residual is its own component in every sink."""
    import sqlite3
    from contextlib import closing

    import lz4.frame
    import msgpack
    from tensorboard.compat.proto.types_pb2 import DT_DOUBLE

    from tests.test_townlet.helpers.reward_ledger import reconcile
    from tests.test_townlet.regressions.test_episode_lane_sinks import chart_value, events_for
    from townlet.demo.database import DemoDatabase
    from townlet.demo.runner import DemoRunner

    def drive(d: dict[str, Any]) -> None:
        # 2**24 + x rounds to 2**24 in float32 for 0 <= x <= 1, so the delivered reward drops the intrinsic term.
        _constant_drive(d, base_reward=2**24)

    pack = _pack(tmp_path, drive=drive, intrinsic=_count_curiosity())
    steps = 3
    level_dir = pack / "levels" / LEVEL
    document = read_level_documents(level_dir)
    document["run"]["identity"]["worlds"] = 1
    document["level"]["episode"]["time_limit"] = steps
    document["run"]["envelope"]["recording"] = {
        "output_dir": "recordings",
        "max_queue_size": 100,
        "lane": 0,
        "compression": "lz4",
        "criteria": {"periodic": {"interval": 1}},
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

    decoded = msgpack.unpackb(lz4.frame.decompress((runner.recordings_root / recording["file_path"]).read_bytes()), raw=False)
    assert len(decoded["steps"]) == steps
    for frame in decoded["steps"]:
        assert frame["reward"] == frame["extrinsic_reward"] == 2**24
        assert 0.0 < frame["intrinsic_reward"] <= 1.0
        assert frame["composition_reward"] == -frame["intrinsic_reward"]
        assert frame["reward"] == sum(frame[part] for part in parts)
    intrinsic = math.fsum(frame["intrinsic_reward"] for frame in decoded["steps"])
    chart = events_for(runner)
    chart_row = {
        f"{name.lower()}_reward": chart_value(chart, f"agent_0/Episode/{name}_Reward", episode=0, dtype=DT_DOUBLE)
        for name in ("Total", "Extrinsic", "Intrinsic", "Shaping", "Composition")
    }
    for row in (episode, recording, decoded["metadata"], chart_row):
        assert row["total_reward"] == row["extrinsic_reward"] == steps * 2**24
        assert row["intrinsic_reward"] == pytest.approx(intrinsic, rel=1e-12)
        assert row["composition_reward"] == pytest.approx(-intrinsic, rel=1e-12)
        reconcile(row["total_reward"], *(row[part] for part in parts))


@pytest.mark.parametrize("paired", [False, True], ids=["novelty", "work-rest"])
@pytest.mark.parametrize(
    ("recurrent", "prioritized", "previous_version"),
    [(False, False, 8), (False, True, 15), (True, False, 15), (True, True, 16)],
    ids=["flat", "flat-per", "recurrent", "recurrent-per"],
)
def test_replay_checkpoint_retains_delivered_reward_and_its_realised_evidence(
    tmp_path: Path, recurrent: bool, prioritized: bool, previous_version: int, paired: bool
) -> None:
    from tests.test_townlet.integration.test_recurrent_bptt_runtime import RECURRENT_SLOTS
    from townlet.demo.runner import DemoRunner
    from townlet.training.checkpoint_utils import load_checkpoint_for_mode
    from townlet.training.load_modes import select_latest_checkpoint
    from townlet.training.replay_contract import FlatReplayRequest, PrioritizedReplayPolicy, SequentialReplayRequest, UniformReplayPolicy

    def drive(d: dict[str, Any]) -> None:
        if paired:
            d["delivery"] = "min(combined, 0.75)"
            d["extrinsic"] = [
                _term("work", "1.0", "tick == 1"),
                _term("rest", "1.0", "tick == 2"),
                {**_term("unpaid", "5.0"), "weight": "0.0"},
                _term("excluded", "5.0", "tick == 3"),
            ]
            d["shaping"] = []
            return
        # A first-visit count bonus of 1.0 on top of the 2.0 extrinsic: the delivered 3.0 is neither component.
        _constant_drive(d, base_reward=2.0)

    pack = _pack(tmp_path, drive=drive, intrinsic=None if paired else _count_curiosity())
    level_dir = pack / "levels" / LEVEL
    config = read_level_documents(level_dir)
    config["run"]["identity"]["worlds"] = 1
    length = 2 if paired else 1
    config["level"]["episode"]["time_limit"] = length
    # Fill and evict one entire episode. The second episode must stand on its own.
    config["learner"]["replay"].update(capacity=length, min_size=length, batch_size=1)
    write_level_documents(level_dir, config)
    brain_path = pack / "brain.yaml"
    brain = yaml.safe_load(brain_path.read_text())["brain"]
    if recurrent:
        brain.update(RECURRENT_SLOTS)
        # The pack's energy and health are declared twins; a token_set brain tells them apart
        # with a learned slot embedding, which binds under a nonlinear row encoder.
        brain["encoder"] = {
            **brain["encoder"],
            "slot_identity": "learned",
            "item_join": "coordinates",
            "row_encoder": {"mode": "interaction_mlp", "hidden_width": 16},
        }
        author_recurrent_pack(pack, length=length, sequence_mode="fixed_full", retention_mode="whole_episode", objective="window_mean")
    if prioritized:
        prioritize_level(level_dir / "learner.yaml", alpha=0.6, beta=0.4, annealing=False, sampling_mode="successive_without_replacement")
    brain_path.write_text(yaml.safe_dump({"brain": brain}))
    with DemoRunner(
        config_dir=pack,
        db_path=tmp_path / "metrics.db",
        checkpoint_dir=tmp_path / "checkpoints",
        level_name=LEVEL,
        max_episodes=2 if paired else 1,
    ) as runner:
        runner.run()
        replay = runner.population.replay_buffer
        run_id = runner.training_run.run_id
        checkpoint = select_latest_checkpoint(runner.checkpoint_dir, run_id=run_id)
        assert checkpoint is not None and checkpoint.next_episode == (2 if paired else 1)
        wire = load_checkpoint_for_mode(checkpoint.path, source_run_id=run_id, requested_mode="learned_fresh_episode")
        payload = wire["population_state"]["replay_buffer"]
        if recurrent:
            options = replay.replay_options
            request = SequentialReplayRequest(1, length, length, options)
        else:
            policy = (
                PrioritizedReplayPolicy(type="prioritized", sampling_mode="successive_without_replacement")
                if prioritized
                else UniformReplayPolicy(type="uniform")
            )
            request = FlatReplayRequest(length, length, policy)
        rows = payload["episodes"][0] if recurrent else payload
        assert len(rows["rewards"]) == length
        for restored in (False, True):
            if restored:
                replay.load_from_serialized(payload, lineage=None)
            sampled = replay.sample_batch(request, lineage=None)
            layout = sampled.reward_layout
            assert payload["reward_layout"] == layout.describe()
            if recurrent:
                assert sampled.loss_mask.all()
                assert torch.equal(rows["reward_evidence"], sampled.reward_evidence[0].cpu())
            else:
                indices = torch.as_tensor(sampled.sampling.indices.copy())
                assert torch.equal(rows["reward_evidence"][indices], sampled.reward_evidence.cpu())
            if paired:
                work = layout.term(sampled.reward_evidence, "work")
                rest = layout.term(sampled.reward_evidence, "rest")
                unpaid = layout.term(sampled.reward_evidence, "unpaid")
                excluded = layout.term(sampled.reward_evidence, "excluded")
                assert (work["fired"] ^ rest["fired"]).all() and work["fired"].sum() == 1
                assert unpaid["fired"].all() and not excluded["fired"].any()
                assert (unpaid["weights"] == 0).all() and (unpaid["terms"] == 0).all() and (excluded["terms"] == 0).all()
                assert (unpaid["values"] * 2 == 10).all() and (excluded["values"] == 0).all()
                revalued = work["values"] * 2 + rest["terms"]
                assert revalued[work["fired"]].item() == 2 and revalued[rest["fired"]].item() == 1
                assert (sampled.rewards == 0.75).all()
                assert (layout.components(sampled.reward_evidence, sampled.rewards)["adjustment"] == -0.25).all()
            else:
                assert rows["rewards"][0].item() == sampled.rewards.item() == 3
                alive = layout.term(sampled.reward_evidence, "alive")
                assert alive["fired"].item() and alive["values"].item() == alive["terms"].item() == 2
                ledger = layout.components(sampled.reward_evidence, sampled.rewards)
                assert ledger["intrinsic_fired"].item()
                assert ledger["provider_intrinsic_raw"].item() == ledger["intrinsic"].item() == 1
                assert ledger["adjustment"].item() == ledger["composition"].item() == 0

        expected = payload["reward_layout"]
        for change in (
            {"base_weight": True},
            {"program_id": "changed"},
            {"term_ids": expected["term_ids"][::-1]},
            {"term_ids": ["different"]},
        ):
            with pytest.raises(ValueError, match="reward layout"):
                replay.load_from_serialized({**payload, "reward_layout": {**expected, **change}}, lineage=None)
        for damage in ("missing", "short", "invalid", "novelty", "delivered", "receipt"):
            bad = replay.serialize()
            record = bad["episodes"][0] if recurrent else bad
            if damage == "missing":
                del record["reward_evidence"]
            elif damage == "short":
                record["reward_evidence"] = record["reward_evidence"][:, :-1]
            elif damage == "delivered":
                record["rewards"][0] = 999.0
            elif damage == "receipt":
                record["reward_evidence"][0, -1] = 999.0
            elif damage == "novelty":
                record["reward_evidence"][0, -7] += 1
            else:
                record["reward_evidence"][0, 0] = 2
            with pytest.raises(ValueError, match="key set|reward"):
                replay.load_from_serialized(bad, lineage=None)
            latest = replay.serialize()
            intact = latest["episodes"][0] if recurrent else latest
            assert torch.equal(intact["reward_evidence"].cpu(), rows["reward_evidence"])
            assert torch.equal(intact["rewards"].cpu(), rows["rewards"])
        with pytest.raises(ValueError, match="format_version"):
            replay.load_from_serialized({**payload, "format_version": previous_version}, lineage=None)


def test_recurrent_padding_cannot_turn_into_a_lesson():
    from tests.test_townlet.helpers.reward_ledger import synthetic_evidence
    from townlet.training.replay_contract import SequentialReplayRequest, SequentialUniformReplayPolicy
    from townlet.training.reward_evidence import RewardLayout
    from townlet.training.sequential_replay_buffer import SequentialReplayBuffer

    layout = RewardLayout("short", ("feedback",), ("extrinsic",), (), None, True)
    policy = SequentialUniformReplayPolicy(
        type="sequential_uniform", sequence_mode="adaptive_prefix", retention_mode="whole_episode", sequence_objective="window_mean"
    )
    replay = SequentialReplayBuffer.for_replay(
        4, torch.device("cpu"), options=policy, action_dim=1, legality_mode="captured", reward_layout=layout
    )
    reward = torch.tensor([3.0])
    evidence = synthetic_evidence(layout, reward)
    replay.store_captured_episode(
        {
            "observations": torch.zeros(1, 1),
            "actions": torch.tensor([0]),
            "rewards": reward,
            "next_observations": torch.ones(1, 1),
            "dones": torch.tensor([False]),
            "reward_evidence": evidence,
        },
        next_action_masks=torch.tensor([[True]]),
        legality_recorded=torch.tensor([True]),
        collected_stage=0,
    )
    replay.load_from_serialized(replay.serialize(), lineage=None)
    batch = replay.sample_batch(SequentialReplayRequest(1, 1, 4, policy), lineage=None)
    assert batch.loss_mask.tolist() == [[True, False, False, False]]
    assert torch.equal(batch.reward_evidence[batch.loss_mask], evidence)
    assert not batch.reward_evidence[~batch.loss_mask].any()


def test_replay_recovers_a_small_component_lost_between_large_opposite_payments():
    from townlet.training.reward_evidence import RewardLayout

    layout = RewardLayout("cancellation", ("work", "cost"), ("extrinsic", "shaping"), (), 1.0, True)
    terms = torch.tensor([[1e20], [-1e20]])
    one = torch.ones(1)
    rewards = torch.zeros(1)
    rows = layout.pack(
        {
            "reward_terms": {
                "fired": torch.ones_like(terms).bool(),
                "values": terms,
                "weights": torch.ones_like(terms),
                "terms": terms,
                "potentials": terms[:0],
            },
            "intrinsic_weight": one,
            "reward_components": {
                "provider_intrinsic_raw": one,
                "runtime_intrinsic_scale": one,
                "intrinsic_raw": one,
                "intrinsic_fired": one.bool(),
                "intrinsic": one,
                "extrinsic": terms[0],
                "shaping": terms[1],
            },
        },
        rewards,
    )
    assert layout.valid_payments(rows, rewards)
    assert layout.components(rows, rewards)["composition"].item() == -1.0


def test_interrupted_run_retains_the_diagnostic_prefix_outside_training_history(tmp_path: Path, monkeypatch) -> None:
    from townlet.demo.database import DemoDatabase
    from townlet.demo.runner import DemoRunner
    from townlet.population.vectorized import VectorizedPopulation

    pack = _pack(tmp_path, drive=lambda d: _constant_drive(d, base_reward=0.1))
    level_dir = pack / "levels" / LEVEL
    # This test needs a live prefix even after the meters are depleted.
    drop_lethal_terminals(level_dir)
    config = read_level_documents(level_dir)
    config["run"]["identity"]["worlds"] = 1
    config["level"]["episode"]["time_limit"] = 101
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
            level_name=LEVEL,
            max_episodes=1,
        ) as runner,
        pytest.raises(KeyboardInterrupt) as caught,
    ):
        runner.run()
    assert caught.value is interruption
    assert caught.value.__cause__ is None
    with DemoDatabase(db) as reopened:
        assert latest_episodes(reopened, limit=100) == []
    (ending,) = runner.episode_termination
    assert ending.reason == "shutdown" and ending.survival_time == 100
    total, extrinsic, intrinsic, shaping, adjustment = runner.population.episode_reward_prefix(lane=0, steps=100)
    assert total == extrinsic == 100 * torch.tensor(0.1).item()
    assert intrinsic == shaping == adjustment == 0
    assert runner._last_native_checkpoint["population_state"]["replay_buffer"]["size"] == 0


def test_a_large_constant_term_is_paid_exactly(tmp_path: Path) -> None:
    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d, base_reward=2**24)

    env, step = _start(_pack(tmp_path, drive=drive))
    result = _act(env, step, "WAIT")
    assert result.rewards.tolist() == [2**24]
    assert result.info["reward_components"]["composition"].tolist() == [0.0]


def test_rounded_vfs_reward_with_first_visit_curiosity_publishes_the_exact_residual(tmp_path: Path, monkeypatch) -> None:
    import lz4.frame
    import msgpack

    from townlet.demo.database import DemoDatabase
    from townlet.demo.runner import DemoRunner
    from townlet.universe.compilers.rewards import RewardRuntime

    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d)
        d["extrinsic"] = [_term("large_signal", "large_signal")]

    pack = _pack(
        tmp_path,
        drive=drive,
        intrinsic=_count_curiosity(),
        variables=lambda v: v["declarations"].append(_engine_scalar("large_signal", float(2**60))),
    )
    level_dir = pack / "levels" / LEVEL
    document = read_level_documents(level_dir)
    document["run"]["identity"]["worlds"] = 1
    document["level"]["episode"]["time_limit"] = 1
    document["run"]["envelope"]["recording"] = {
        "output_dir": "recordings",
        "max_queue_size": 100,
        "lane": 0,
        "compression": "lz4",
        "criteria": {"periodic": {"interval": 1}},
    }
    write_level_documents(level_dir, document)
    db_path = tmp_path / "demo.db"
    calculate = RewardRuntime.apply

    def assert_device_composition(self, *args, **kwargs):
        result = calculate(self, *args, **kwargs)
        delivered, components = result.delivered, result.components
        residual = components["composition"]
        assert residual.device == delivered.device and residual.dtype == torch.float64
        assert residual.tolist() == [-1.0]  # Even the device ledger accounts for the lost unit.
        return result

    monkeypatch.setattr(RewardRuntime, "apply", assert_device_composition)
    with DemoRunner(
        config_dir=pack,
        db_path=db_path,
        checkpoint_dir=tmp_path / "checkpoints",
        level_name=LEVEL,
        max_episodes=1,
    ) as runner:
        runner.run()
    with DemoDatabase(db_path) as database:
        (row,) = latest_episodes(database, limit=100)
        (recording,) = database.list_scoped_recordings(run_id=runner.training_run.run_id, lane=0)
    frame = msgpack.unpackb(lz4.frame.decompress((runner.recordings_root / recording["file_path"]).read_bytes()), raw=False)["steps"][0]
    assert frame["composition_reward"] == -1.0  # The stored frame uses the exact scalar ledger.
    assert [row[f"{name}_reward"] for name in ("total", "extrinsic", "intrinsic", "shaping", "composition")] == [
        2**60,
        2**60,
        1.0,
        0.0,
        -1.0,
    ]


def test_dac_rejects_nonfinite_component(tmp_path: Path) -> None:
    def drive(d: dict[str, Any]) -> None:
        _constant_drive(d)
        d["extrinsic"] = [_term("large_signal", "(large_signal) * (16777216.0)")]

    pack = _pack(tmp_path, drive=drive, variables=lambda v: v["declarations"].append(_engine_scalar("large_signal", float(2**126))))
    env, step = _start(pack)
    with pytest.raises(ValueError, match=r"L0_test.*term 'large_signal'.*lane 0.*outside its domain"):
        _act(env, step, "WAIT")


@pytest.fixture
def recorded_vfs_runner(tmp_path: Path):
    """Supply a known VFS input trace while running the real DAC, learner and sinks."""
    from townlet.demo.runner import DemoRunner

    def build(values: list[float], *, amplify: bool, rnd: bool = False, episodes: int = 1) -> DemoRunner:
        def drive(d: dict[str, Any]) -> None:
            _constant_drive(d)
            d["extrinsic"] = [_term("signal", "(signal) * (16777216.0)" if amplify else "signal")]

        intrinsic = (
            {
                "strategy": "rnd",
                "base_weight": 1.0,
                "weight": "1.0",
                "initial_weight": 1.0,
                "scope": "shared",
                "rnd_config": {"feature_dim": 128, "learning_rate": 0.0001, "predictor_batch_size": 32},
            }
            if rnd
            else None
        )
        pack = _pack(
            tmp_path, drive=drive, intrinsic=intrinsic, variables=lambda v: v["declarations"].append(_engine_scalar("signal", 0.0))
        )
        level_dir = pack / "levels" / LEVEL
        config = read_level_documents(level_dir)
        config["run"]["identity"]["worlds"] = 1
        config["level"]["episode"]["time_limit"] = len(values)
        config["run"]["envelope"]["checkpoint_interval"] = 1
        config["run"]["envelope"]["recording"] = {
            "output_dir": "recordings",
            "max_queue_size": 100,
            "lane": 0,
            "compression": "lz4",
            "criteria": {"periodic": {"interval": 1}},
        }
        write_level_documents(level_dir, config)

        rules = [
            {
                "id": f"reward_input_{tick}",
                "phase": "after_effects",
                "condition": f"tick == {tick}",
                # The conditions never hold together, but the compile check cannot prove it: each
                # storing rule on `signal` authors a priority, or the set refuses as order-dependent.
                "priority": tick,
                "writes": [
                    {
                        "variable_id": "signal",
                        "expression": repr(value),
                        "composition": "overwrite",
                        "condition": None,
                        "clamp": None,
                        "phase": None,
                        "priority": None,
                        "telemetry_label": None,
                    }
                ],
            }
            for tick, value in enumerate(values)
        ]
        append_rules(pack, rules)
        return DemoRunner(
            config_dir=pack,
            db_path=tmp_path / "demo.db",
            checkpoint_dir=tmp_path / "checkpoints",
            max_episodes=episodes,
            level_name=LEVEL,
        )

    return build


def test_reward_cancellation_keeps_replay_and_all_episode_sinks_exactly_equal(recorded_vfs_runner) -> None:
    import lz4.frame
    import msgpack
    from tensorboard.compat.proto.types_pb2 import DT_DOUBLE

    from tests.test_townlet.regressions.test_episode_lane_sinks import chart_value, events_for
    from townlet.demo.database import DemoDatabase
    from townlet.environment.reward_ledger import RunningTotal

    values = [float(2**60), 1.0, float(-(2**60))]
    with recorded_vfs_runner(values, amplify=False) as runner:
        runner.run()

    with DemoDatabase(runner.db_path) as database:
        (episode,) = latest_episodes(database, limit=100)
        (recording,) = database.list_scoped_recordings(run_id=runner.training_run.run_id, lane=0)
    decoded = msgpack.unpackb(lz4.frame.decompress((runner.recordings_root / recording["file_path"]).read_bytes()), raw=False)
    steps = decoded["steps"]
    assert [step["reward"] for step in steps] == values
    total, prefixes = RunningTotal(()), []
    for step in steps:
        total = total.plus(step["reward"])
        prefixes.append(total.value)
    assert prefixes == [values[0], values[0], 1.0]
    assert episode["total_reward"] == recording["total_reward"] == decoded["metadata"]["total_reward"] == 1.0
    assert episode["extrinsic_reward"] == recording["extrinsic_reward"] == decoded["metadata"]["extrinsic_reward"] == 1.0
    (lane,) = runner.population.completed_outcomes
    assert lane.reward_total == lane.reward_extrinsic == 1.0
    chart = events_for(runner)
    assert chart_value(chart, "agent_0/Episode/Total_Reward", episode=0, dtype=DT_DOUBLE) == 1.0
    assert chart_value(chart, "agent_0/Episode/Extrinsic_Reward", episode=0, dtype=DT_DOUBLE) == 1.0


@pytest.mark.parametrize("source,committed", [("dac", 0), ("rnd", 0), ("provider-return", 0), ("rnd", 1), ("provider-return", 1)])
def test_nonfinite_reward_fails_run_without_committing_open_episode(recorded_vfs_runner, monkeypatch, source, committed) -> None:
    from tests.test_townlet.regressions.test_episode_lane_sinks import events_for
    from townlet.demo.database import DemoDatabase
    from townlet.demo.runner import DemoRunner
    from townlet.environment.reward_ledger import NonFiniteRewardError
    from townlet.exploration.rnd import RNDExploration
    from townlet.training.load_modes import select_latest_checkpoint

    reward_calls = 0
    last_good = None
    if source != "dac":
        compute = RNDExploration.compute_intrinsic_rewards

        def poison_tick_two(self, observations, *, update_stats):
            nonlocal reward_calls, last_good
            reward_calls += 1
            if reward_calls == 3 * committed + 2:
                if committed:
                    last_good = select_latest_checkpoint(runner.checkpoint_dir, run_id=runner.training_run.run_id)
                    assert last_good is not None and last_good.next_episode == 1
                if source == "provider-return":
                    return observations.new_full((len(observations),), float("inf"))
                with monkeypatch.context() as patch:
                    patch.setattr(self.predictor_network, "forward", lambda obs: torch.full_like(self.fixed_network(obs), float("inf")))
                    return compute(self, observations, update_stats=update_stats)
            return compute(self, observations, update_stats=update_stats)

        monkeypatch.setattr(RNDExploration, "compute_intrinsic_rewards", poison_tick_two)
    expected = {
        "dac": r"L0_test.*term 'signal'.*lane 0.*outside its domain",
        "rnd": "RND produced nonfinite novelty",
        "provider-return": "provider returned nonfinite novelty",
    }
    inputs = [1.0, float(2**126), 1.0] if source == "dac" else [1.0, 2.0, 3.0]
    with recorded_vfs_runner(inputs, amplify=True, rnd=source != "dac", episodes=committed + 1) as runner:
        with pytest.raises(NonFiniteRewardError, match=expected[source]):
            runner.run()
    if source != "dac":
        assert reward_calls == 3 * committed + 2

    if committed:
        assert runner.current_episode == 1
        run_id = runner.training_run.run_id
        assert select_latest_checkpoint(runner.checkpoint_dir, run_id=run_id) == last_good
        with DemoDatabase(runner.db_path) as database:
            assert database.get_system_state("training_status") == "failed"
            assert [row["episode_id"] for row in latest_episodes(database, limit=100)] == [0]
            assert owned_batch(database, 0) is not None and owned_batch(database, 1) is None
            recordings = database.list_scoped_recordings(run_id=run_id, lane=0)
            assert [row["episode_id"] for row in recordings] == [0]
        assert runner.recorder is not None and runner.recordings_root is not None
        assert set(runner.recorder.output_dir.rglob("*.lz4")) == {runner.recordings_root / recordings[0]["file_path"]}
        assert runner.population.runtime_registry.get_owned_batch(1) is None
        events = events_for(runner)
        assert [point.step for point in events.Tensors("Owned/Batch/text_summary")] == [0]
        for tag in events.Tags()["tensors"]:
            if "/Episode/" in tag:
                assert [point.step for point in events.Tensors(tag)] == [0]
        # Recovery must load the exact last good publication and replace only the failed suffix.
        with DemoRunner(
            config_dir=runner.db_path.parent / "pack",
            db_path=runner.db_path,
            checkpoint_dir=runner.checkpoint_dir,
            max_episodes=2,
            level_name=LEVEL,
        ) as resumed:
            resumed.run()
        assert resumed._loaded_model.checkpoint == last_good
        with DemoDatabase(runner.db_path) as database:
            assert [row["episode_id"] for row in latest_episodes(database, limit=100)] == [1, 0]
            assert owned_batch(database, 1) is not None
        return

    assert runner.current_episode == 0
    with DemoDatabase(runner.db_path) as database:
        assert database.get_system_state("training_status") == "failed"
        assert latest_episodes(database, limit=100) == []
        assert owned_batch(database, 0) is None
        assert database.list_scoped_recordings(run_id=runner.training_run.run_id, lane=0) == []
    assert runner.recorder is not None
    assert not list(runner.recorder.output_dir.rglob("*.lz4"))
    assert runner.population.runtime_registry.get_owned_batch(0) is None
    (ending,) = runner.episode_termination
    assert ending.reason == "failure" and ending.terminal is None
    assert select_latest_checkpoint(runner.checkpoint_dir, run_id=runner.training_run.run_id) is None
    tags = events_for(runner).Tags()
    assert not tags["scalars"]
    telemetry = ("Owned/Batch", "Drive/", "Learner/", "Brain/", "Replay/", "Curiosity/")
    assert not any(tag.startswith(telemetry) or "/Episode/" in tag for tag in tags["tensors"])


@pytest.mark.asyncio
@pytest.mark.parametrize("consumer", ["viewer", "evaluation"])
async def test_served_reward_cancellation_keeps_the_small_contribution(tmp_path: Path, recorded_vfs_runner, consumer: str) -> None:
    from townlet.config.world_roster import WorldRosterDeclaration
    from townlet.demo.live_inference import LiveInferenceServer
    from townlet.demo.policy_evaluation import _run_episode

    values = [float(2**60), 1.0, float(-(2**60))]
    with recorded_vfs_runner(values, amplify=False):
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
            server._begin_served_episode([0])
            (first,) = server._advance_served_episode()
            (second,) = server._advance_served_episode()
            update, end = server._advance_served_episode()
            assert [step["reward"] for step in (first, second, update)] == values
            assert [step["cumulative_total_reward"] for step in (first, second, update)] == [values[0], values[0], 1.0]
            assert end["total_reward"] == end["extrinsic_reward"] == end["reward_metric_total"] == 1.0
        else:
            (record,), measurements = _run_episode(server, None, observer=None, inputs=[])
            assert measurements.aggregates() == {"episode_length": {"value": 3.0, "samples": 1, "excluded": 0}}
            assert record["total_reward"] == record["reward_components"]["extrinsic"] == record["metric_reward"] == 1.0
    finally:
        await server.shutdown()
