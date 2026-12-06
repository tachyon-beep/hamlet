"""Driver smoke test: produces a valid trace file in-process (WS-7)."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from townlet.environment.manual_physical import ManualPhysicalSession
from townlet.oracle import driver
from townlet.oracle.trace_io import TRACE_FORMAT_VERSION, load_trace
from townlet.universe.compiler import UniverseCompiler

PACK = "configs/default_curriculum"
LEVEL = "L0_0_minimal"
WORLD_IDS = ("oracle-A", "oracle-B", "oracle-C", "oracle-D")
SCENARIO_POLICY = "legal-actions-exact-horizon-v1"


@pytest.mark.parametrize("logical_pack", ("../other", "outside-link"))
def test_driver_rejects_pack_outside_declared_root(tmp_path: Path, logical_pack: str) -> None:
    pack_root = tmp_path / "root"
    pack_root.mkdir()
    outside = tmp_path / "other"
    outside.mkdir()
    (pack_root / "outside-link").symlink_to(outside, target_is_directory=True)
    out = tmp_path / "trace.npz"
    with pytest.raises(ValueError, match="inside its declared pack root"):
        driver.run_trace(
            pack=logical_pack,
            pack_root=str(pack_root),
            level=LEVEL,
            num_agents=4,
            world_ids=WORLD_IDS,
            scenario_policy=SCENARIO_POLICY,
            steps=1,
            seed=42,
            device="cpu",
            out=out,
        )
    assert not out.exists()


def test_driver_writes_a_loadable_trace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    observed = []
    step = ManualPhysicalSession.step

    def observe(session, *, accepted, actions):
        result = step(session, accepted=accepted, actions=actions)
        assert result.accepted is accepted
        assert result.receipt.kind == "manual_physical_step"
        assert result.receipt.accepted is accepted
        assert result.receipt.world_ids == WORLD_IDS
        observed.append(result.receipt.physical_tick)
        return result

    monkeypatch.setattr(ManualPhysicalSession, "step", observe)
    out = tmp_path / "trace.npz"
    driver.run_trace(
        pack=PACK,
        pack_root=".",
        level=LEVEL,
        num_agents=4,
        steps=3,
        seed=42,
        device="cpu",
        out=out,
        world_ids=WORLD_IDS,
        scenario_policy=SCENARIO_POLICY,
    )
    trace = load_trace(out)
    assert observed == [1, 2, 3]
    assert trace.params.level == LEVEL
    assert trace.params.seed == 42
    assert trace.obs.shape[0] == 4  # steps + 1, reset included
    assert trace.obs.shape[1] == 4  # num_agents
    assert trace.rewards.shape == (3, 4)
    assert trace.dones.shape == (3, 4)
    assert trace.dones.dtype == np.bool_
    assert trace.actions.shape == (3, 4)
    assert trace.actions.dtype == np.int64
    assert trace.action_source == "seeded-random"
    with np.load(out, allow_pickle=False) as archive:
        meta = json.loads(str(archive["meta"]))
    assert meta["world_ids"] == list(WORLD_IDS)
    assert meta["scenario_policy"] == SCENARIO_POLICY
    # Provenance hashes: shared universe hashes plus the selected level's hashes.
    assert trace.hashes["vfs_hash"]
    assert trace.hashes["observation_schema_hash"]
    assert trace.hashes["learner_hash"]
    assert trace.hashes["run_hash"]
    # FIX 5: the driver records the code root it actually imported townlet
    # from, so the harness can catch a failed PYTHONPATH injection.
    assert trace.code_root
    assert Path(trace.code_root).name == "src"


def test_driver_format_version_matches_trace_io() -> None:
    """driver.py is self-contained and cannot import trace_io.py, so the two
    modules' TRACE_FORMAT_VERSION constants must be kept in sync by hand."""
    assert driver.TRACE_FORMAT_VERSION == TRACE_FORMAT_VERSION == 4


def test_driver_is_deterministic_for_same_seed(tmp_path: Path) -> None:
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    for out in (a, b):
        driver.run_trace(
            pack=PACK,
            pack_root=".",
            level=LEVEL,
            num_agents=4,
            steps=3,
            seed=42,
            device="cpu",
            out=out,
            world_ids=WORLD_IDS,
            scenario_policy=SCENARIO_POLICY,
        )
    ta, tb = load_trace(a), load_trace(b)
    np.testing.assert_array_equal(ta.obs, tb.obs)
    np.testing.assert_array_equal(ta.rewards, tb.rewards)
    np.testing.assert_array_equal(ta.actions, tb.actions)
    np.testing.assert_array_equal(ta.dones, tb.dones)


def test_driver_source_is_self_contained() -> None:
    """The injected current driver is independent of the harness package."""
    source = Path(driver.__file__).read_text()
    assert not re.search(r"from\s+townlet\.oracle|import\s+townlet\.oracle", source)


def _run(tmp_path, out_name, actions_path=None, steps=3, seed=7):
    from townlet.oracle.driver import run_trace

    out = tmp_path / out_name
    run_trace(
        pack="configs/test/model_config",
        pack_root=str(Path.cwd()),
        level="L0_test",
        num_agents=2,
        steps=steps,
        seed=seed,
        device="cpu",
        out=out,
        actions_path=actions_path,
        world_ids=WORLD_IDS[:2],
        scenario_policy=SCENARIO_POLICY,
    )
    return np.load(out.with_suffix(".npz")) if not out.name.endswith(".npz") else np.load(out)


def test_scripted_actions_are_stepped_verbatim(tmp_path):
    first = _run(tmp_path, "a.npz")
    recorded = first["actions"]
    script = tmp_path / "script.npz"
    np.savez_compressed(script, actions=recorded)
    replay = _run(tmp_path, "b.npz", actions_path=script)
    np.testing.assert_array_equal(replay["actions"], recorded)
    meta = json.loads(str(replay["meta"]))
    assert meta["action_source"].startswith("scripted:")
    # Same seed + same actions ⇒ identical dynamics on one tree:
    np.testing.assert_array_equal(replay["obs"], first["obs"])
    np.testing.assert_array_equal(replay["rewards"], first["rewards"])
    np.testing.assert_array_equal(replay["dones"], first["dones"])


def test_scripted_actions_wrong_shape_refuses(tmp_path):
    script = tmp_path / "bad.npz"
    np.savez_compressed(script, actions=np.zeros((99, 2), dtype=np.int64))
    with pytest.raises(ValueError, match="actions shape"):
        _run(tmp_path, "c.npz", actions_path=script)


def test_scripted_actions_out_of_range_refuses(tmp_path):
    script = tmp_path / "oob.npz"
    np.savez_compressed(script, actions=np.full((3, 2), 10_000, dtype=np.int64))
    with pytest.raises(ValueError, match="action_dim"):
        _run(tmp_path, "d.npz", actions_path=script)


def test_scripted_actions_wrong_key_refuses(tmp_path):
    script = tmp_path / "nokey.npz"
    np.savez_compressed(script, foo=np.zeros((3, 2), dtype=np.int64))
    with pytest.raises(ValueError, match="no 'actions' array"):
        _run(tmp_path, "e.npz", actions_path=script)


def test_scripted_actions_non_integer_dtype_refuses(tmp_path):
    script = tmp_path / "float.npz"
    np.savez_compressed(script, actions=np.zeros((3, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="not integer"):
        _run(tmp_path, "f.npz", actions_path=script)


def test_scripted_action_illegal_in_actual_predecessor_refuses(tmp_path):
    universe = UniverseCompiler().compile(Path("configs/test/model_config"), primary_level="L0_test", use_cache=False)
    ids = universe.get_level("L0_test").runtime_action_space.action_ids
    # The seeded initial placement is off the affordance. WAIT leaves the
    # first lane there, so INTERACT is in range yet illegal on step two.
    actions = np.full((3, 2), ids["WAIT"], dtype=np.int64)
    actions[1, 0] = ids["INTERACT"]
    script = tmp_path / "illegal-interaction.npz"
    np.savez_compressed(script, actions=actions)

    with pytest.raises(ValueError, match=rf"illegal scripted action at step 2, lane 0 .* action {ids['INTERACT']}"):
        _run(tmp_path, "illegal-trace.npz", actions_path=script)
    assert not (tmp_path / "illegal-trace.npz").exists()


def test_final_terminal_vector_succeeds_and_next_vector_refuses(tmp_path):
    pack = tmp_path / "pack"
    shutil.copytree("configs/test/model_config", pack)
    training = pack / "levels" / "L0_test" / "curriculum.yaml"
    source = training.read_text()
    assert "time_limit: 1000" in source
    training.write_text(source.replace("time_limit: 1000", "time_limit: 2"))
    # A declared terminal ends both worlds on step two: energy is lethal at zero. The step cap ends nothing.
    bars = pack / "levels" / "L0_test" / "bars.yaml"
    declared = bars.read_text()
    assert declared.count("passive: 0.01") == 1
    bars.write_text(declared.replace("passive: 0.01", "passive: 0.5"))
    universe = UniverseCompiler().compile(pack, primary_level="L0_test", use_cache=False)
    wait_id = universe.get_level("L0_test").runtime_action_space.action_ids["WAIT"]

    def attempt(steps: int, out: Path) -> None:
        script = tmp_path / f"wait-{steps}.npz"
        np.savez_compressed(script, actions=np.full((steps, 2), wait_id, dtype=np.int64))
        driver.run_trace(
            pack="pack",
            pack_root=str(tmp_path),
            level="L0_test",
            num_agents=2,
            steps=steps,
            seed=7,
            device="cpu",
            out=out,
            actions_path=script,
            world_ids=WORLD_IDS[:2],
            scenario_policy=SCENARIO_POLICY,
        )

    final_trace = tmp_path / "exact.npz"
    attempt(2, final_trace)
    np.testing.assert_array_equal(load_trace(final_trace).dones, [[False, False], [True, True]])
    refused_trace = tmp_path / "too-long.npz"
    with pytest.raises(ValueError, match=r"all worlds finished before requested step 3"):
        attempt(3, refused_trace)
    assert not refused_trace.exists()
